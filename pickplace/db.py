"""SQLite log of every episode.

    python -m pickplace.db          # print the saved queries for the latest run
"""
import sqlite3
from pathlib import Path

PATH = Path("outputs") / "episodes.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY, run_id TEXT, seed INTEGER, goal TEXT,
    crowded INTEGER, success INTEGER, reason TEXT, placed INTEGER,
    sim_seconds REAL);
CREATE TABLE IF NOT EXISTS boxes (
    episode_id INTEGER REFERENCES episodes(id), moment TEXT, box INTEGER,
    color TEXT, x REAL, y REAL, z REAL, yaw REAL);
CREATE TABLE IF NOT EXISTS steps (
    episode_id INTEGER REFERENCES episodes(id), idx INTEGER, skill TEXT,
    slot INTEGER, result TEXT, t_start REAL, t_end REAL);
"""

LATEST = "(SELECT run_id FROM episodes ORDER BY id DESC LIMIT 1)"

QUERIES = {
    "success rate by skill": f"""
        SELECT skill, COUNT(*) AS n,
               ROUND(100.0 * SUM(result = 'ok') / COUNT(*), 1) AS success_pct,
               ROUND(AVG(t_end - t_start), 2) AS mean_s
        FROM steps JOIN episodes e ON e.id = episode_id
        WHERE e.run_id = {LATEST} GROUP BY skill""",
    "episodes and cycle time": f"""
        SELECT goal, crowded, COUNT(*) AS episodes, SUM(success) AS passed,
              ROUND(SUM(CASE WHEN success = 1 THEN sim_seconds END) / SUM(CASE WHEN success = 1 THEN placed END), 2) AS s_per_box
        FROM episodes WHERE run_id = {LATEST} GROUP BY goal, crowded""",
    "failure reasons": f"""
        SELECT reason, COUNT(*) AS n FROM episodes
        WHERE run_id = {LATEST} AND success = 0 GROUP BY reason""",
}


def connect(path=PATH):
    path.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def log_episode(con, episode, boxes, steps):
    """episode: dict of columns. boxes and steps: rows without the episode id."""
    with con:                                  # one transaction
        cols = ", ".join(episode)
        marks = ", ".join("?" * len(episode))
        eid = con.execute(f"INSERT INTO episodes ({cols}) VALUES ({marks})",
                          list(episode.values())).lastrowid
        con.executemany("INSERT INTO boxes VALUES (?,?,?,?,?,?,?,?)",
                        [(eid, *row) for row in boxes])
        con.executemany("INSERT INTO steps VALUES (?,?,?,?,?,?,?)",
                        [(eid, k, *row) for k, row in enumerate(steps)])
    return eid


def report(con):
    lines = []
    for name, sql in QUERIES.items():
        cur = con.execute(sql)
        lines.append(f"-- {name}")
        lines.append(" | ".join(d[0] for d in cur.description))
        lines += [" | ".join(str(v) for v in row) for row in cur] or ["(none)"]
    return "\n".join(lines)


if __name__ == "__main__":
    con = connect()
    print(report(con))
    con.close()
