"""Тема 4. Работа с БД. Python 3.12, запуск: python lab.py."""
import gc
import shutil
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
import psutil
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
TODAY = date.today()


def measure(label, operation):
    """Измеряем время и прирост пикового RSS относительно начала операции."""
    gc.collect()
    proc = psutil.Process()
    base = proc.memory_info().rss
    peak = base
    stop = Event()

    def sample():
        nonlocal peak
        while not stop.wait(0.005):
            peak = max(peak, proc.memory_info().rss)

    worker = Thread(target=sample)
    worker.start()
    start = perf_counter()
    try:
        result = operation()
        elapsed = perf_counter() - start
        peak = max(peak, proc.memory_info().rss)
    finally:
        stop.set()
        worker.join()
    print(f"{label}: {elapsed:.4f} с, пик RSS {peak/2**20:.1f} МиБ, прирост {(peak-base)/2**20:.1f} МиБ")
    return result


# 1. Используем имена таблиц из SQL.txt. Стаж измеряем в полных годах.
with closing(sqlite3.connect(DATA / "test.db")) as db:
    db.executescript("DROP TABLE IF EXISTS Teacher; DROP TABLE IF EXISTS School;")
    db.executescript((ROOT / "SQL.txt").read_text(encoding="utf-8-sig"))
    print("Версия SQLite", db.execute("SELECT sqlite_version()").fetchone()[0], "Дата", TODAY)
    for teacher, raw in db.execute("SELECT Teacher_Id, Joining_Date FROM Teacher").fetchall():
        start = date(*map(int, raw.split("-")))
        years = TODAY.year - start.year - ((TODAY.month, TODAY.day) < (start.month, start.day))
        db.execute("UPDATE Teacher SET Experience=? WHERE Teacher_Id=?", (years, teacher))
    db.commit()
    school = ["ID школы", "Название школы", "Количество мест"]
    teacher = ["ID учителя", "Имя учителя", "ID школы", "Дата начала работы",
               "Специализация", "Зарплата", "Опыт работы"]
    join = """SELECT Teacher_Id, Teacher_Name, School_Id, School_Name, Joining_Date,
                     Speciality, Salary, Experience FROM Teacher JOIN School USING(School_Id)"""
    for query, labels in [("SELECT * FROM School", school), ("SELECT * FROM Teacher", teacher),
                          (join, teacher[:3] + ["Название школы"] + teacher[3:])]:
        for row in db.execute(query):
            print()
            for label, value in zip(labels, row, strict=True):
                print(f"{label}: {value}")

# 2. Работаем с копией, чтобы повторный запуск не добавлял студентов дважды.
shutil.copyfile(ROOT / "Students.db", DATA / "Students.db")
with closing(sqlite3.connect(DATA / "Students.db")) as db:
    students = pd.read_sql("SELECT * FROM Students", db)
    print(students)
    ids = np.arange(1, 4) + students.Student_id.max()
    new = pd.DataFrame({"Student_id": ids, "Student_name": ["Алла", "Андрей", "Роман"],
                        "School_id": [1, 2, 3]})
    new.to_sql("Students", db, if_exists="append", index=False)
    db.execute("""CREATE TABLE Cars (Car TEXT NOT NULL, Student_Id INTEGER PRIMARY KEY
                  REFERENCES Students(Student_id))""")
    pd.DataFrame({"Car": ["Kia", "Lada", "Ford"], "Student_Id": ids}).to_sql(
        "Cars", db, index=False, if_exists="append")
    cars = pd.read_sql("""SELECT Student_name AS Student_Name, Car
                          FROM Students JOIN Cars USING(Student_Id) ORDER BY Student_Id""", db)
    assert len(cars) == 3
    print(cars)
    cars.to_excel(ROOT / "task2.xlsx", index=False)

# 3. SQLAlchemy
engine = create_engine("sqlite:///" + (DATA / "lab.db").as_posix())
rng = np.random.default_rng(42)
n = 200_000
df = pd.DataFrame({
    "id": np.arange(n), "name": [f"Employee {i}" for i in range(n)],
    "department": rng.choice(["IT", "Finance", "HR", "Sales"], n),
    "salary": rng.integers(30_000, 160_001, n),
    "hire_date": pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3400, n), unit="D")
})
df.to_sql("employees", engine, if_exists="replace", index=False)
table = pd.read_sql_table("employees", engine)
query = pd.read_sql_query("SELECT * FROM employees ORDER BY id", engine, parse_dates=["hire_date"])
pd.testing.assert_frame_equal(table.sort_values("id").reset_index(drop=True), query)
print(table.head())
del table, query

# 4. Параметры передаются отдельно от текста SQL.
stmt = text("SELECT * FROM employees WHERE salary >= :minimum").bindparams(minimum=145000)


def in_pandas():
    full = pd.read_sql("SELECT * FROM employees", engine)
    print("Загружено байт", full.memory_usage(deep=True).sum())
    return full.loc[full.salary >= 145000].reset_index(drop=True)


a = measure("Фильтр pandas", in_pandas)
b = measure("Фильтр SQL", lambda: pd.read_sql(stmt, engine))
print("При фильтрации в SQL загружено байт", b.memory_usage(deep=True).sum())
pd.testing.assert_frame_equal(a, b)

# 5. Сравнение трёх способов агрегации
with closing(sqlite3.connect(DATA / "lab.db")) as db:
    for start in range(0, 2_000_000, 100_000):
        batch = pd.DataFrame({"id": np.arange(start, start + 100_000),
                              "kind": rng.integers(0, 10, 100_000),
                              "amount": rng.integers(1, 1000, 100_000)})
        batch.to_sql("events", db, if_exists="append" if start else "replace", index=False)

    def chunks():
        parts = []
        for block in pd.read_sql("SELECT * FROM events", db, chunksize=100_000):
            parts.append(block.groupby("kind").amount.sum())
        return pd.concat(parts).groupby(level=0).sum()

    full = measure("2 млн строк целиком", lambda: pd.read_sql(
        "SELECT * FROM events", db).groupby("kind").amount.sum())
    small = measure("По 100 000 строк", chunks)
    sql = measure("Группировка SQL", lambda: pd.read_sql(
        "SELECT kind, SUM(amount) AS amount FROM events GROUP BY kind ORDER BY kind",
        db, index_col="kind").amount)
    pd.testing.assert_series_equal(full, small)
    pd.testing.assert_series_equal(full, sql)
    print(sql)

    # 6. Одинаковые пять столбцов, транзакция с фиксацией для каждого варианта.
    rows = df.assign(hire_date=df.hire_date.dt.strftime("%Y-%m-%d"))
    schema = """(id INTEGER PRIMARY KEY, name TEXT NOT NULL, department TEXT NOT NULL,
                 salary INTEGER NOT NULL, hire_date TEXT NOT NULL)"""

    def bulk():
        db.execute("DROP TABLE IF EXISTS native")
        db.execute("CREATE TABLE native " + schema)
        db.executemany("INSERT INTO native VALUES (?,?,?,?,?)", rows.itertuples(index=False, name=None))
        db.commit()

    measure("to_sql", lambda: rows.to_sql("standard", db, index=False, if_exists="replace"))
    measure("multi", lambda: rows.to_sql("multi", db, index=False, if_exists="replace",
                                         method="multi", chunksize=150))
    measure("executemany", bulk)
    for name in ["standard", "multi", "native"]:
        assert db.execute(f"SELECT COUNT(*), SUM(salary) FROM {name}").fetchone() == (n, df.salary.sum())
    for mode in ["append", "replace"]:
        rows.iloc[:0].to_sql("target", db, index=False, if_exists="replace")
        measure(mode, lambda: rows.to_sql("target", db, index=False, if_exists=mode))

    # 7. Индекс для выборки по дате. Усредняем 30 запросов.
    select = "SELECT SUM(salary) FROM native WHERE hire_date=?"
    params = (rows.hire_date.iloc[0],)
    for indexed in (False, True):
        if indexed:
            db.execute("CREATE INDEX idx_hire ON native(hire_date)")
        print(db.execute("EXPLAIN QUERY PLAN " + select, params).fetchall())
        start = perf_counter()
        for _ in range(30):
            answer = db.execute(select, params).fetchone()[0]
        print("Индекс", indexed, "среднее, мс", (perf_counter() - start) * 1000 / 30)
        assert answer == rows.loc[rows.hire_date == params[0], "salary"].sum()
    print(df.dtypes, db.execute("PRAGMA table_info(native)").fetchall())
    print("int64 и Int64 → INTEGER, float64 → REAL, bool → INTEGER 0/1, "
          "строки и категории → TEXT, даты → TEXT ISO в native.")

    # 8. Сравниваем чтение Parquet и полный путь с загрузкой в SQLite.
    path = DATA / "staff.parquet"
    df.to_parquet(path, index=False)
    agg = "SELECT department, AVG(salary) AS avg_salary FROM {} GROUP BY department ORDER BY department"

    def sqlite_path():
        pd.read_parquet(path).to_sql("stage", db, index=False, if_exists="replace")
        return pd.read_sql(agg.format("stage"), db)

    with closing(duckdb.connect()) as con:
        direct = measure("DuckDB", lambda: con.execute(
            agg.format("read_parquet(?)"), [str(path)]).df())
    indirect = measure("pandas → SQLite → pandas", sqlite_path)
    pd.testing.assert_frame_equal(direct, indirect)
    print(direct)

# 9. ETL
extract = text("""SELECT id, name, department, salary, hire_date
                  FROM employees WHERE salary >= :minimum""").bindparams(minimum=60000)
staff = pd.read_sql(extract, engine, parse_dates=["hire_date"])
staff["salary_group"] = pd.cut(staff.salary, [0, 80000, 120000, np.inf],
                               labels=["low", "medium", "high"], right=False)
staff["days_worked"] = (pd.Timestamp(TODAY) - staff.hire_date).dt.days
staff.to_sql("staff_report", engine, if_exists="replace", index=False)
report = pd.read_sql("""SELECT department, salary_group, COUNT(*) AS employees,
                        ROUND(AVG(days_worked), 1) AS avg_days, ROUND(AVG(salary), 2) AS avg_salary
                        FROM staff_report GROUP BY department, salary_group ORDER BY 1, 2""", engine)
assert report.employees.sum() == len(staff)
print(report.to_string(index=False))
report.to_csv(ROOT / "report.csv", index=False)
engine.dispose()
