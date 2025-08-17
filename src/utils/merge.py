import json
import os
import re
import sqlite3
import csv
from typing import Dict, List, Set, Tuple


def strip_quotes(name: str) -> str:
    """去除SQLite标识符可能存在的引号/反引号/方括号，并转换为小写。"""
    if name is None:
        return ""
    name = name.strip()
    if (name.startswith('`') and name.endswith('`')) or (name.startswith('"') and name.endswith('"')):
        name = name[1:-1]
    if name.startswith('[') and name.endswith(']'):
        name = name[1:-1]
    return name.strip().lower()


def get_database_schema(db_path: str) -> str:
    """连接到SQLite数据库，返回所有CREATE TABLE语句拼接的schema文本。"""
    schema_parts: List[str] = []
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        # 仅获取用户表，排除sqlite系统表
        cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;")
        for name, create_sql in cur.fetchall():
            if create_sql:
                # 统一以分号结尾
                create_sql = create_sql.strip()
                if not create_sql.endswith(';'):
                    create_sql += ';'
                schema_parts.append(create_sql)
        conn.close()
    except Exception as e:
        print(f"[WARN] Error reading database {db_path}: {e}")
    return "\n\n".join(schema_parts)


def build_alias_map(sql: str) -> Tuple[Set[str], Dict[str, str]]:
    """解析SQL中的表和别名映射，返回(真实表集合, 别名->真实表 映射)。"""
    tables: Set[str] = set()
    alias_map: Dict[str, str] = {}
    # 清理注释
    cleaned = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)

    # 捕获 FROM/JOIN 后的表 与 可选别名（AS/空格）
    # e.g., FROM frpm AS T1, JOIN `schools` T2, FROM [my table] AS x
    pattern = r"\b(?:FROM|JOIN)\s+([`\"\[]?[A-Za-z_][\w$]*[`\"\]]?)(?:\s+(?:AS\s+)?([`\"\[]?[A-Za-z_][\w$]*[`\"\]]?))?"
    for m in re.finditer(pattern, cleaned, flags=re.IGNORECASE):
        table_raw = m.group(1)
        alias_raw = m.group(2) if m.lastindex and m.group(2) else None
        table = strip_quotes(table_raw)
        tables.add(table)
        if alias_raw:
            alias = strip_quotes(alias_raw)
            if alias and alias != table:
                alias_map[alias] = table
    return tables, alias_map


def parse_sql_for_target_schema(sql: str) -> Tuple[Set[str], Set[str]]:
    """从SQL中解析出涉及的表和列集合。列以 real_table.column 形式（小写）。
    支持反引号/双引号/方括号包裹的列名（可包含空格和特殊字符）。
    当仅涉及一个表时，会将未限定且被引号包裹的列名归属到该表。
    """
    tables, alias_map = build_alias_map(sql)
    columns: Set[str] = set()

    # 捕获形如 x.y 的列引用（x可以是表或别名），y 可以是被引号/括号包裹的复杂标识符
    col_pattern = r"(?i)([`\"\[]?[A-Za-z_][\w$]*[`\"\]]?)\s*\.\s*(`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[A-Za-z_][\w$]*)"
    for m in re.finditer(col_pattern, sql):
        left = strip_quotes(m.group(1))  # 表或别名
        raw_col = m.group(2)
        col = strip_quotes(raw_col)
        base_table = alias_map.get(left, left)
        if base_table:
            columns.add(f"{base_table}.{col}")
            if base_table not in tables and left not in alias_map:
                tables.add(base_table)

    # 当只有一个表时，尝试将未限定的、被引号包裹的列归属到该表
    if len(tables) == 1:
        only_table = next(iter(tables))
        unqual_pattern = r"`([^`]+)`|\"([^\"]+)\"|\[([^\]]+)\]"
        for m in re.finditer(unqual_pattern, sql):
            token = m.group(1) or m.group(2) or m.group(3)
            if not token:
                continue
            col = strip_quotes(token)
            # 如果该列已通过限定形式捕获，则跳过
            if any(col == c.split('.', 1)[1] for c in columns if '.' in c):
                continue
            columns.add(f"{only_table}.{col}")

    return tables, columns


def format_target_schema(tables: Set[str], columns: Set[str]) -> str:
    tables_str = ", ".join(sorted(tables))
    columns_str = ", ".join(sorted(columns))
    return f"###Tables: {tables_str};\n###Columns: {columns_str};"


def load_sampled_sqls(question_id: int, db_id: str, sqls_dir: str) -> List[str]:
    """根据 question_id 和 db_id 从采样SQL目录加载对应文件的SQL列表，优先从'all_sqls'键读取。"""
    all_sqls: List[str] = []
    id_str = str(question_id)
    for fname in os.listdir(sqls_dir):
        # 文件名形如: 123_financial.json 或 0_california_schools.json
        m = re.match(r"^(\d+)_([A-Za-z0-9_]+)\.json$", fname)
        if not m:
            continue
        qid, db = m.group(1), m.group(2)
        if qid == id_str and db.lower() == db_id.lower():
            fpath = os.path.join(sqls_dir, fname)
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                # 参考 0_california_schools.json：是一个列表，其中对象包含 'all_sqls'
                if isinstance(data, list):
                    for el in data:
                        if isinstance(el, dict):
                            if isinstance(el.get('all_sqls'), list):
                                all_sqls.extend([str(x) for x in el['all_sqls']])
                            elif isinstance(el.get('sqls'), list):
                                all_sqls.extend([str(x) for x in el['sqls']])
                            elif 'sql' in el:
                                all_sqls.append(str(el['sql']))
                        else:
                            # 直接的字符串列表
                            all_sqls.append(str(el))
                elif isinstance(data, dict):
                    if isinstance(data.get('all_sqls'), list):
                        all_sqls.extend([str(x) for x in data['all_sqls']])
                    elif isinstance(data.get('sqls'), list):
                        all_sqls.extend([str(x) for x in data['sqls']])
                    elif 'sql' in data:
                        all_sqls.append(str(data['sql']))
                # 找到匹配文件后结束
                break
            except Exception as e:
                print(f"[WARN] Failed to load {fpath}: {e}")
    return all_sqls


def main():
    # 固定路径（按你的要求）
    dev_json_path = r"e:\\code\\reverse_schema\\dev\\dev_20240627\\dev.json"
    databases_dir = r"e:\\code\\reverse_schema\\dev\\dev_20240627\\dev_databases\\dev_databases"
    sqls_dir = r"e:\\code\\reverse_schema\\64_qwen7B_dev_cpt\\64_qwen7B_cpt"
    output_path = r"e:\\code\\reverse_schema\\data\\merged_data.json"
    csv_output_path = r"e:\\code\\reverse_schema\\data\\merged_data.csv"

    print("Loading dev.json...")
    with open(dev_json_path, 'r', encoding='utf-8') as f:
        dev_data = json.load(f)

    results: List[dict] = []
    total = len(dev_data)
    print(f"Processing {total} questions...")

    for idx, item in enumerate(dev_data):
        if idx % 100 == 0:
            print(f"  progress: {idx}/{total}")
        question_id = int(item.get('question_id', idx))
        db_id = str(item.get('db_id', '')).strip()
        question = str(item.get('question', '')).strip()
        sql_query = str(item.get('SQL', '')).strip()

        # 获取数据库schema
        db_path = os.path.join(databases_dir, db_id, f"{db_id}.sqlite")
        database_schema = ''
        if os.path.exists(db_path):
            database_schema = get_database_schema(db_path)
        else:
            print(f"[WARN] Database not found: {db_path}")

        # 加载采样SQL
        all_sqls = load_sampled_sqls(question_id, db_id, sqls_dir)

        # 从query解析target_schema
        tables, columns = parse_sql_for_target_schema(sql_query)
        target_schema = format_target_schema(tables, columns)

        results.append({
            'question_id': question_id,
            'db_id': db_id,
            'question': question,
            'query': sql_query,
            'database_schema': database_schema,
            'all_sqls': all_sqls,
            'target_schema': target_schema,
        })

    # 保存结果(JSON)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # 另存为CSV（为兼容Excel，使用utf-8-sig 并处理换行与逗号）
    fieldnames = ['question_id', 'db_id', 'question', 'query', 'database_schema', 'all_sqls', 'target_schema']
    with open(csv_output_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            safe_row = dict(row)
            # 将列表转为JSON字符串，避免CSV中结构丢失
            safe_row['all_sqls'] = json.dumps(safe_row.get('all_sqls', []), ensure_ascii=False)
            writer.writerow(safe_row)

    print(f"Done. {len(results)} items saved to {output_path} and {csv_output_path}")


if __name__ == '__main__':
    main()