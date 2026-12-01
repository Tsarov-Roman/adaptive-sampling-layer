"""
Сховище розв'язків.

Зберігає результати розв'язання модальних задач у форматі HDF5 разом з
метаданими, достатніми для оцінки достовірності кожного запису.

Що зберігається
---------------

Переміщення на контурі для кожної моди та відновлені з них колові
напруження. Вибір обґрунтовано обсягом: матриця оператора при шестистах
вузлах займає близько п'ятдесяти мегабайтів, поле у сітці двісті на
двісті близько двох, а переміщення на контурі двадцять сім кілобайтів.
Різниця з матрицею сягає двох тисяч разів, тоді як усе інше з переміщень
відновлюється: напруження через відомі граничні співвідношення, поле у
довільній точці через інтегральне подання.

Структура файлу
---------------

Гібридна схема з двох частин. Групи `/solutions/<ключ>` містять масиви
розв'язку та атрибути з параметрами. Плоска таблиця `/index` дублює
параметри всіх записів у вигляді масиву, придатного для швидкого пошуку
за діапазонами: читати сотні наборів атрибутів по одному повільно, а
таблицю з тисячі рядків видно за один прохід.

Ключ запису будується з канонізованих параметрів, тому фізично
однакові задачі, задані по-різному, потрапляють в один запис.

Метадані
--------

Кожен запис несе кількість вузлів, довжину ряду, нев'язку, числа
обумовленості блоків, версію коду та дату. Версія коду обов'язкова: за
час розробки чотири рази виявлялися помилки, після яких попередні
результати ставали недійсними, і без позначки відрізнити правильні
записи від хибних неможливо. При читанні запису, зробленого старішою
версією, сховище видає попередження.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np

try:
    import h5py
except ImportError as exc:  # pragma: no cover
    raise ImportError("сховище потребує h5py: pip install h5py") from exc

import lsie

INDEX_FIELDS = ("h_over_a", "nu", "omega", "ends", "n_nodes", "n_modes",
                "shape_dim", "residual", "cond_max")


@dataclass
class SolutionKey:
    """Канонізовані параметри задачі, що визначають запис."""

    h_over_a: float
    nu: float
    omega: float = 0.0
    ends: str = "sliding"          # sliding або diaphragm
    shape: tuple = ()              # координати форми після канонізації
    load: str = "linear"           # профіль навантаження за товщиною

    def digest(self) -> str:
        payload = {
            "h": round(self.h_over_a, 10),
            "nu": round(self.nu, 10),
            "om": round(self.omega, 10),
            "ends": self.ends,
            "load": self.load,
            "shape": [round(float(v), 10) for v in self.shape],
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(raw.encode("utf8")).hexdigest()[:16]


@dataclass
class SolutionMeta:
    """Метадані, що описують якість конкретного розв'язку."""

    n_nodes: int
    n_modes: int
    residual: float = 0.0
    cond: tuple = ()
    code_version: str = ""
    created: str = ""
    note: str = ""

    def finalise(self) -> "SolutionMeta":
        self.code_version = self.code_version or lsie.__version__
        self.created = self.created or _dt.datetime.now().isoformat(timespec="seconds")
        return self


@dataclass
class Solution:
    """Один запис сховища."""

    key: SolutionKey
    meta: SolutionMeta
    contour: np.ndarray                    # координати вузлів, зчеплені по модах
    displacement: np.ndarray               # (сума n_k, 3) комплексні
    stress: np.ndarray | None = None       # (сума n_k,) комплексні
    gamma: np.ndarray | None = None        # власні числа мод
    offsets: np.ndarray | None = None      # межі мод у зчеплених масивах

    @classmethod
    def from_modes(cls, key, meta, contours, displacements,
                   stresses=None, gamma=None) -> "Solution":
        """Складання запису зі списків помодових масивів.

        Кожна мода має власну дискретизацію контуру, бо потрібна
        кількість вузлів зростає з номером моди. Масиви тому зчіплюються
        в один, а межі мод зберігаються окремо: без них розділити дані
        назад неможливо.
        """
        lens = [len(c) for c in contours]
        offs = np.cumsum([0] + lens)
        return cls(
            key=key, meta=meta,
            contour=np.concatenate(contours),
            displacement=np.concatenate(displacements),
            stress=np.concatenate(stresses) if stresses is not None else None,
            gamma=np.asarray(gamma) if gamma is not None else None,
            offsets=offs.astype(np.int64))

    def mode(self, k: int):
        """Дані однієї моди за її порядковим номером, починаючи з нуля."""
        if self.offsets is None:
            raise ValueError("розмітка мод відсутня")
        a, b = int(self.offsets[k]), int(self.offsets[k + 1])
        return {
            "contour": self.contour[a:b],
            "displacement": self.displacement[a:b],
            "stress": None if self.stress is None else self.stress[a:b],
            "gamma": None if self.gamma is None else float(self.gamma[k]),
        }

    @property
    def n_modes(self) -> int:
        return 0 if self.offsets is None else len(self.offsets) - 1

    def nbytes(self) -> int:
        total = self.contour.nbytes + self.displacement.nbytes
        if self.stress is not None:
            total += self.stress.nbytes
        return total


class SolutionStore:
    """Файлове сховище розв'язків."""

    def __init__(self, path: str, mode: str = "a"):
        self.path = path
        self.mode = mode

    # --- запис ---------------------------------------------------------------

    def put(self, sol: Solution, overwrite: bool = False) -> str:
        key = sol.key.digest()
        sol.meta.finalise()
        with h5py.File(self.path, self.mode) as f:
            grp = f.require_group("solutions")
            if key in grp:
                if not overwrite:
                    return key
                del grp[key]
            g = grp.create_group(key)
            g.create_dataset("contour", data=sol.contour, compression="gzip")
            g.create_dataset("displacement", data=sol.displacement,
                             compression="gzip")
            if sol.stress is not None:
                g.create_dataset("stress", data=sol.stress, compression="gzip")
            if sol.gamma is not None:
                g.create_dataset("gamma", data=sol.gamma)
            if sol.offsets is not None:
                g.create_dataset("offsets", data=sol.offsets)
            for k, v in asdict(sol.key).items():
                g.attrs[k] = json.dumps(list(v)) if isinstance(v, tuple) else v
            for k, v in asdict(sol.meta).items():
                g.attrs[k] = json.dumps(list(v)) if isinstance(v, tuple) else v
            self._reindex(f)
        return key

    def _reindex(self, f) -> None:
        """Перебудова плоскої таблиці параметрів."""
        grp = f.get("solutions")
        if grp is None:
            return
        rows, keys = [], []
        for key, g in grp.items():
            shape = json.loads(g.attrs.get("shape", "[]"))
            cond = json.loads(g.attrs.get("cond", "[]"))
            rows.append([
                float(g.attrs["h_over_a"]), float(g.attrs["nu"]),
                float(g.attrs["omega"]),
                0.0 if g.attrs["ends"] == "sliding" else 1.0,
                float(g.attrs["n_nodes"]), float(g.attrs["n_modes"]),
                float(len(shape)), float(g.attrs.get("residual", 0.0)),
                float(max(cond) if cond else 0.0),
            ])
            keys.append(key)
        if "index" in f:
            del f["index"]
        if "index_keys" in f:
            del f["index_keys"]
        f.create_dataset("index", data=np.array(rows, dtype=float))
        f.create_dataset("index_keys",
                         data=np.array(keys, dtype=h5py.string_dtype()))

    # --- читання -------------------------------------------------------------

    def get(self, key: str | SolutionKey, quiet: bool = False) -> Solution:
        digest = key.digest() if isinstance(key, SolutionKey) else key
        with h5py.File(self.path, "r") as f:
            g = f["solutions"][digest]
            ver = str(g.attrs.get("code_version", ""))
            if not quiet and ver and ver < lsie.__version__:
                warnings.warn(
                    "запис зроблено версією %s, поточна %s: результат може бути "
                    "недійсним" % (ver, lsie.__version__), RuntimeWarning)
            k = SolutionKey(
                h_over_a=float(g.attrs["h_over_a"]), nu=float(g.attrs["nu"]),
                omega=float(g.attrs["omega"]), ends=str(g.attrs["ends"]),
                shape=tuple(json.loads(g.attrs.get("shape", "[]"))),
                load=str(g.attrs.get("load", "linear")))
            m = SolutionMeta(
                n_nodes=int(g.attrs["n_nodes"]), n_modes=int(g.attrs["n_modes"]),
                residual=float(g.attrs.get("residual", 0.0)),
                cond=tuple(json.loads(g.attrs.get("cond", "[]"))),
                code_version=ver, created=str(g.attrs.get("created", "")),
                note=str(g.attrs.get("note", "")))
            return Solution(
                key=k, meta=m,
                contour=g["contour"][...],
                displacement=g["displacement"][...],
                stress=g["stress"][...] if "stress" in g else None,
                gamma=g["gamma"][...] if "gamma" in g else None,
                offsets=g["offsets"][...] if "offsets" in g else None)

    def keys(self) -> list[str]:
        with h5py.File(self.path, "r") as f:
            grp = f.get("solutions")
            return sorted(grp.keys()) if grp else []

    def index(self) -> tuple[np.ndarray, list[str]]:
        """Плоска таблиця параметрів та відповідні ключі."""
        with h5py.File(self.path, "r") as f:
            if "index" not in f:
                return np.zeros((0, len(INDEX_FIELDS))), []
            keys = [k.decode() if isinstance(k, bytes) else str(k)
                    for k in f["index_keys"][...]]
            return f["index"][...], keys

    def find(self, **ranges) -> list[str]:
        """Пошук за діапазонами параметрів.

        Кожен аргумент задається парою меж, наприклад
        find(h_over_a=(0.5, 2.0), nu=(0.3, 0.35)).
        """
        table, keys = self.index()
        if table.size == 0:
            return []
        mask = np.ones(len(keys), dtype=bool)
        for name, bounds in ranges.items():
            if name not in INDEX_FIELDS:
                raise KeyError("невідоме поле пошуку: " + name)
            col = INDEX_FIELDS.index(name)
            lo, hi = bounds
            mask &= (table[:, col] >= lo) & (table[:, col] <= hi)
        return [k for k, m in zip(keys, mask) if m]

    def stats(self) -> dict:
        """Зведення про наповнення сховища."""
        import os

        table, keys = self.index()
        size = os.path.getsize(self.path) if os.path.exists(self.path) else 0
        return {
            "records": len(keys),
            "file_mb": size / 1e6,
            "per_record_kb": (size / len(keys) / 1024) if keys else 0.0,
            "fields": INDEX_FIELDS,
        }
