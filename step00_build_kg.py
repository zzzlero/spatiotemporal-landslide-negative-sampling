from __future__ import annotations

import json
import ast
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import numpy as np
from rdflib import Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import RDFS, XSD







GRID_XLSX = None
OUTPUT_DIR = None


def configure_paths(grid, output):
    global GRID_XLSX, OUTPUT_DIR, OUTPUT_TTL, OUTPUT_NT, OUTPUT_EDGE_TABLE
    global OUTPUT_ENTITY_EDGE_TABLE, OUTPUT_SUMMARY, OUTPUT_GRID_MAP
    global OUTPUT_ATTRLEVEL_STATS, OUTPUT_ATTRIBUTE_SCHEMA, OUTPUT_REGION_MAP
    GRID_XLSX = Path(grid)
    OUTPUT_DIR = Path(output)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    OUTPUT_TTL = OUTPUT_DIR / "grid_centric_landslide_kg.ttl"
    OUTPUT_NT = OUTPUT_DIR / "grid_centric_landslide_kg.nt"
    OUTPUT_EDGE_TABLE = OUTPUT_DIR / "grid_centric_landslide_kg_edges.csv"
    OUTPUT_ENTITY_EDGE_TABLE = OUTPUT_DIR / "grid_centric_landslide_kg_entity_only_edges.csv"
    OUTPUT_SUMMARY = OUTPUT_DIR / "grid_centric_landslide_kg_summary.json"
    OUTPUT_GRID_MAP = OUTPUT_DIR / "grid_mapping.csv"
    OUTPUT_ATTRLEVEL_STATS = OUTPUT_DIR / "attribute_level_stats.csv"
    OUTPUT_ATTRIBUTE_SCHEMA = OUTPUT_DIR / "attribute_schema_report.csv"
    OUTPUT_REGION_MAP = OUTPUT_DIR / "region_mapping.csv"





GRID_ID_COL = "unique_id"



ADMIN_FIELDS = ["省", "市", "县"]



ATTRIBUTE_FIELD_GROUPS: Dict[str, List[str]] = {
    "terrain": [
        "TWI_等级",
        "平均高程_等级",
        "平均坡度_等级",
        "平均坡向_等级",
        "地貌类型",
    ],
    "hydrology": [
        "距河流距离_等级",
        "河网密度_等级",
    ],
    "infrastructure": [
        "距道路距离_等级",
    ],
    "geology": [
        "距断层距离_等级",
        "地质岩性一级分类",
    ],
    "climate": [
        "年均降雨_等级",
    ],
    "vegetation_landcover": [
        "年平均NDVI_等级",
        "土地利用类型",
        "植被类型",
    ],
    "soil": [
        "土壤二级分类",
    ],
}


GRID_LEVEL_FIELDS = [
    "TWI_等级",
    "距河流距离_等级",
    "距道路距离_等级",
    "距断层距离_等级",
    "年均降雨_等级",
    "平均高程_等级",
    "平均坡度_等级",
    "平均坡向_等级",
    "年平均NDVI_等级",
    "河网密度_等级",
]

GRID_CATEGORY_FIELDS = [
    "土地利用类型",
    "地质岩性一级分类",
    "地貌类型",
    "土壤二级分类",
    "植被类型",
]


EXCLUDED_FROM_ATTRIBUTE_LEVEL = set(
    ADMIN_FIELDS
    + [
        GRID_ID_COL,
        "grid_id",
        "行",
        "列",
        "经度",
        "纬度",
        "x",
        "y",
        "X",
        "Y",
        "dataset",
        "有无滑坡",
        "label",
        "样本类型",
        "负样本类别",
        "子区域",
        "子区域_滑坡类型",
        "滑坡类型",
        "分区",
        "cluster",
        "stratum",
    ]
)

NEIGHBOR_FIELDS = ["N", "S", "E", "W", "NE", "NW", "SE", "SW"]
NEIGHBOR_LIST_FIELD = "邻域网格"






EX = Namespace("http://example.org/landslide_kg/")

CLASS_NAMES = [
    "AdministrativeRegion",
    "Province",
    "City",
    "County",
    "Grid",
    "Attribute",
    "AttributeLevel",
]

PROP_NAMES = [
    "name",
    "regionID",
    "gridID",
    "attrName",
    "attrGroup",
    "levelName",
    "partOfRegion",
    "locatedInProvince",
    "locatedInCity",
    "locatedInCounty",
    "locatedInRegion",      # 保留旧关系名，兼容历史输出；现在指向最细行政区节点
    "hasLevel",
    "hasStaticLevel",       # 仍作为环境属性等级关系，保证下游 Type2 脚本能识别
    "adjacentTo",
    "neighborDirection",
]

for c in CLASS_NAMES:
    setattr(EX, c, URIRef(EX + c))

for p in PROP_NAMES:
    setattr(EX, p, URIRef(EX + p))


@dataclass
class EdgeRecord:
    src: str
    rel: str
    dst: str
    edge_group: str = "grid_centric_kg"
    weight: float = 1.0


EDGE_TABLE: List[EdgeRecord] = []






def log(msg: str):
    print(msg)


def safe_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def standardize_grid_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if GRID_ID_COL not in df.columns:
        raise ValueError(f"缺少字段：{GRID_ID_COL}")

    df[GRID_ID_COL] = df[GRID_ID_COL].astype(str).str.strip()
    return df


def is_valid_value(x) -> bool:
    if pd.isna(x):
        return False

    s = str(x).strip().lower()

    return s not in {
        "",
        "nan",
        "none",
        "null",
        "未知",
        "无",
        "none_type",
    }


def parse_list_like(x) -> List[str]:
    if pd.isna(x):
        return []

    s = str(x).strip()

    if s == "":
        return []

    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, list):
            return [str(i).strip() for i in obj if str(i).strip()]
    except Exception:
        pass

    s = (
        s.replace("[", "")
        .replace("]", "")
        .replace("'", "")
        .replace('"', "")
    )

    return [i.strip() for i in s.split(",") if i.strip()]


def escape_uri(s: str) -> str:
    rep = {
        " ": "_",
        "/": "_sl_",
        "\\": "_bs_",
        "(": "_lp_",
        ")": "_rp_",
        "（": "_lp_",
        "）": "_rp_",
        ",": "_comma_",
        ".": "_dot_",
        ":": "_colon_",
        ";": "_semi_",
        "+": "_plus_",
        "-": "_dash_",
        "=": "_eq_",
        ">": "_gt_",
        "<": "_lt_",
        "#": "_hash_",
        "%": "_pct_",
        "&": "_amp_",
        "?": "_q_",
        "[": "_lb_",
        "]": "_rb_",
        "'": "_sq_",
        '"': "_dq_",
    }

    s = str(s)

    for k, v in rep.items():
        s = s.replace(k, v)

    return s


def add_literal(g: Graph, subj, pred, value, dtype=XSD.string):
    if value is None:
        return

    if isinstance(value, str) and value.strip() == "":
        return

    g.add((subj, pred, Literal(value, datatype=dtype)))


def add_edge(
    g: Graph,
    edge_table: List[EdgeRecord],
    src,
    rel,
    dst,
    edge_group="grid_centric_kg",
    weight=1.0,
):
    g.add((src, rel, dst))
    edge_table.append(
        EdgeRecord(
            str(src),
            str(rel),
            str(dst),
            edge_group,
            float(weight),
        )
    )


def get_or_create_node(
    g: Graph,
    uri: URIRef,
    cls: URIRef,
    name: Optional[str] = None,
):
    g.add((uri, RDF.type, cls))

    if name:
        add_literal(g, uri, EX.name, name)

    return uri


def get_admin_parts(row) -> Tuple[str, str, str]:
    province = safe_str(row.get("省", ""))
    city = safe_str(row.get("市", ""))
    county = safe_str(row.get("县", ""))
    return province, city, county


def get_region_name(row) -> str:
    parts = [x for x in get_admin_parts(row) if x]
    return "_".join(parts) if parts else "UnknownRegion"


def get_env_attribute_fields() -> List[str]:
    fields: List[str] = []
    for _, f_list in ATTRIBUTE_FIELD_GROUPS.items():
        for f in f_list:
            if f not in fields:
                fields.append(f)
    return fields


def get_attribute_group(field_name: str) -> str:
    for group, fields in ATTRIBUTE_FIELD_GROUPS.items():
        if field_name in fields:
            return group
    return "other_environment"


def should_use_as_attribute_level(field_name: str) -> bool:
    if field_name in EXCLUDED_FROM_ATTRIBUTE_LEVEL:
        return False
    return field_name in get_env_attribute_fields()


def create_attribute_and_level(
    g,
    attr_name,
    level_value,
    attr_group,
    attr_cache,
    level_cache,
):
    attr_key = safe_str(attr_name)
    level_val = safe_str(level_value)
    group_key = safe_str(attr_group) or "other_environment"
    level_key = f"{attr_key}::{level_val}"

    if attr_key not in attr_cache:
        attr_uri = URIRef(EX[f"Attribute_{escape_uri(attr_key)}"])
        get_or_create_node(g, attr_uri, EX.Attribute, attr_key)
        add_literal(g, attr_uri, EX.attrName, attr_key)
        add_literal(g, attr_uri, EX.attrGroup, group_key)
        attr_cache[attr_key] = attr_uri
    else:
        attr_uri = attr_cache[attr_key]

    if level_key not in level_cache:
        level_uri = URIRef(
            EX[f"AttributeLevel_{escape_uri(attr_key)}_{escape_uri(level_val)}"]
        )
        get_or_create_node(
            g,
            level_uri,
            EX.AttributeLevel,
            f"{attr_key}:{level_val}",
        )
        add_literal(g, level_uri, EX.attrName, attr_key)
        add_literal(g, level_uri, EX.attrGroup, group_key)
        add_literal(g, level_uri, EX.levelName, level_val)
        add_edge(
            g,
            EDGE_TABLE,
            attr_uri,
            EX.hasLevel,
            level_uri,
            edge_group=f"attribute_schema_{group_key}",
        )
        level_cache[level_key] = level_uri
    else:
        level_uri = level_cache[level_key]

    return attr_uri, level_uri


def create_admin_region_nodes(
    g: Graph,
    row,
    region_cache: Dict[str, URIRef],
) -> Dict[str, Optional[URIRef]]:
    """构建省—市—县层级节点。

    这些关系用于空间定位和审计，不进入 AttributeLevel，不参与环境属性组合。
    """
    province, city, county = get_admin_parts(row)
    out = {"province": None, "city": None, "county": None, "finest": None}

    if province:
        p_key = f"Province::{province}"
        if p_key not in region_cache:
            p_uri = URIRef(EX[f"Province_{escape_uri(province)}"])
            get_or_create_node(g, p_uri, EX.Province, province)
            g.add((p_uri, RDF.type, EX.AdministrativeRegion))
            add_literal(g, p_uri, EX.regionID, province)
            region_cache[p_key] = p_uri
        out["province"] = region_cache[p_key]
        out["finest"] = out["province"]

    if city:
        c_key = f"City::{province}::{city}"
        if c_key not in region_cache:
            c_uri = URIRef(EX[f"City_{escape_uri(province)}_{escape_uri(city)}"])
            get_or_create_node(g, c_uri, EX.City, city)
            g.add((c_uri, RDF.type, EX.AdministrativeRegion))
            add_literal(g, c_uri, EX.regionID, f"{province}_{city}".strip("_"))
            if out["province"] is not None:
                add_edge(
                    g,
                    EDGE_TABLE,
                    c_uri,
                    EX.partOfRegion,
                    out["province"],
                    edge_group="administrative_hierarchy",
                )
            region_cache[c_key] = c_uri
        out["city"] = region_cache[c_key]
        out["finest"] = out["city"]

    if county:
        k_key = f"County::{province}::{city}::{county}"
        if k_key not in region_cache:
            k_uri = URIRef(EX[f"County_{escape_uri(province)}_{escape_uri(city)}_{escape_uri(county)}"])
            get_or_create_node(g, k_uri, EX.County, county)
            g.add((k_uri, RDF.type, EX.AdministrativeRegion))
            add_literal(g, k_uri, EX.regionID, f"{province}_{city}_{county}".strip("_"))
            if out["city"] is not None:
                add_edge(
                    g,
                    EDGE_TABLE,
                    k_uri,
                    EX.partOfRegion,
                    out["city"],
                    edge_group="administrative_hierarchy",
                )
            elif out["province"] is not None:
                add_edge(
                    g,
                    EDGE_TABLE,
                    k_uri,
                    EX.partOfRegion,
                    out["province"],
                    edge_group="administrative_hierarchy",
                )
            region_cache[k_key] = k_uri
        out["county"] = region_cache[k_key]
        out["finest"] = out["county"]

    if out["finest"] is None:
        u_key = "Region::UnknownRegion"
        if u_key not in region_cache:
            u_uri = URIRef(EX["Region_UnknownRegion"])
            get_or_create_node(g, u_uri, EX.AdministrativeRegion, "UnknownRegion")
            add_literal(g, u_uri, EX.regionID, "UnknownRegion")
            region_cache[u_key] = u_uri
        out["finest"] = region_cache[u_key]

    return out






def load_grid_table() -> pd.DataFrame:
    if GRID_XLSX.suffix.lower() == ".csv":
        grid_df = pd.read_csv(GRID_XLSX, encoding="utf-8-sig", dtype={GRID_ID_COL: str}, low_memory=False)
    else:
        grid_df = pd.read_excel(GRID_XLSX, engine="openpyxl")
    grid_df = standardize_columns(grid_df)
    grid_df = standardize_grid_ids(grid_df)

    env_fields = get_env_attribute_fields()

    keep_cols = [GRID_ID_COL] + list(
        dict.fromkeys(
            env_fields
            + ADMIN_FIELDS
            + ["行", "列"]
            + NEIGHBOR_FIELDS
            + [NEIGHBOR_LIST_FIELD]
        )
    )

    keep_cols = [c for c in keep_cols if c in grid_df.columns]

    missing_env_fields = [c for c in env_fields if c not in grid_df.columns]
    missing_admin_fields = [c for c in ADMIN_FIELDS if c not in grid_df.columns]

    if missing_env_fields:
        raise KeyError(f"Missing static attribute fields: {missing_env_fields}")
    if not (set(NEIGHBOR_FIELDS) <= set(grid_df.columns) or NEIGHBOR_LIST_FIELD in grid_df.columns):
        raise KeyError("Supply the eight neighbor fields or the neighbor list.")

    if missing_admin_fields:
        print("⚠️ 以下行政区划字段在网格表中不存在，将自动跳过：")
        print(missing_admin_fields)

    grid_df = (
        grid_df[keep_cols]
        .drop_duplicates(subset=[GRID_ID_COL])
        .reset_index(drop=True)
    )

    return grid_df






def build_grid_centric_kg(grid_df: pd.DataFrame):
    EDGE_TABLE.clear()

    g = Graph()
    g.bind("ex", EX)
    g.bind("rdfs", RDFS)

    attr_cache: Dict[str, URIRef] = {}
    level_cache: Dict[str, URIRef] = {}

    region_cache: Dict[str, URIRef] = {}
    grid_cache: Dict[str, URIRef] = {}


    level_grid_df: Dict[str, Set[str]] = {}


    level_meta: Dict[str, Dict[str, str]] = {}


    schema_rows: List[Dict[str, str]] = []

    all_candidate_fields = sorted(set(get_env_attribute_fields() + ADMIN_FIELDS))
    for f in all_candidate_fields:
        schema_rows.append(
            {
                "field_name": f,
                "field_role": (
                    "environment_attribute_level"
                    if should_use_as_attribute_level(f)
                    else "administrative_or_excluded"
                ),
                "attribute_group": get_attribute_group(f) if should_use_as_attribute_level(f) else "",
                "used_as_attribute_level": int(should_use_as_attribute_level(f)),
                "used_as_region_relation": int(f in ADMIN_FIELDS),
            }
        )

    for _, row in grid_df.iterrows():
        grid_id = safe_str(row[GRID_ID_COL])

        if grid_id == "":
            continue

        grid_uri = URIRef(EX[f"Grid_{escape_uri(grid_id)}"])
        get_or_create_node(g, grid_uri, EX.Grid, grid_id)
        add_literal(g, grid_uri, EX.gridID, grid_id)
        grid_cache[grid_id] = grid_uri


        region_nodes = create_admin_region_nodes(g, row, region_cache)
        if region_nodes.get("province") is not None:
            add_edge(
                g,
                EDGE_TABLE,
                grid_uri,
                EX.locatedInProvince,
                region_nodes["province"],
                edge_group="grid_administrative_location",
            )
        if region_nodes.get("city") is not None:
            add_edge(
                g,
                EDGE_TABLE,
                grid_uri,
                EX.locatedInCity,
                region_nodes["city"],
                edge_group="grid_administrative_location",
            )
        if region_nodes.get("county") is not None:
            add_edge(
                g,
                EDGE_TABLE,
                grid_uri,
                EX.locatedInCounty,
                region_nodes["county"],
                edge_group="grid_administrative_location",
            )


        add_edge(
            g,
            EDGE_TABLE,
            grid_uri,
            EX.locatedInRegion,
            region_nodes["finest"],
            edge_group="grid_administrative_location",
        )



        for f in get_env_attribute_fields():
            if not should_use_as_attribute_level(f):
                continue
            if f in row.index and is_valid_value(row[f]):
                attr_group = get_attribute_group(f)
                _, lv_uri = create_attribute_and_level(
                    g,
                    f,
                    row[f],
                    attr_group,
                    attr_cache,
                    level_cache,
                )

                add_edge(
                    g,
                    EDGE_TABLE,
                    grid_uri,
                    EX.hasStaticLevel,
                    lv_uri,
                    edge_group="grid_environment_attribute",
                )

                lv_key = str(lv_uri)
                level_grid_df.setdefault(lv_key, set()).add(grid_id)
                level_meta[lv_key] = {
                    "attribute_name": f,
                    "attribute_group": attr_group,
                    "level_name": safe_str(row[f]),
                }


        added_neighbors = set()

        for nf in NEIGHBOR_FIELDS:
            if nf not in row.index:
                continue

            ngid = safe_str(row[nf])

            if not ngid or ngid == grid_id:
                continue

            key = tuple(sorted([grid_id, ngid]))

            if key in added_neighbors:
                continue

            neigh_uri = URIRef(EX[f"Grid_{escape_uri(ngid)}"])
            get_or_create_node(g, neigh_uri, EX.Grid, ngid)

            add_edge(
                g,
                EDGE_TABLE,
                grid_uri,
                EX.adjacentTo,
                neigh_uri,
                edge_group="grid_spatial_adjacency",
            )
            add_edge(
                g,
                EDGE_TABLE,
                neigh_uri,
                EX.adjacentTo,
                grid_uri,
                edge_group="grid_spatial_adjacency",
            )

            add_literal(g, grid_uri, EX.neighborDirection, f"{nf}:{ngid}")

            added_neighbors.add(key)

        if NEIGHBOR_LIST_FIELD in row.index:
            for ngid in parse_list_like(row[NEIGHBOR_LIST_FIELD]):
                if not ngid or ngid == grid_id:
                    continue

                key = tuple(sorted([grid_id, ngid]))

                if key in added_neighbors:
                    continue

                neigh_uri = URIRef(EX[f"Grid_{escape_uri(ngid)}"])
                get_or_create_node(g, neigh_uri, EX.Grid, ngid)

                add_edge(
                    g,
                    EDGE_TABLE,
                    grid_uri,
                    EX.adjacentTo,
                    neigh_uri,
                    edge_group="grid_spatial_adjacency",
                )
                add_edge(
                    g,
                    EDGE_TABLE,
                    neigh_uri,
                    EX.adjacentTo,
                    grid_uri,
                    edge_group="grid_spatial_adjacency",
                )

                added_neighbors.add(key)


    total_grids = max(int(grid_df[GRID_ID_COL].nunique()), 1)

    stat_rows = []

    for lv_uri, grids in level_grid_df.items():
        df_count = len(grids)
        idf = float(np.log((total_grids + 1) / (df_count + 1)) + 1.0)
        meta = level_meta.get(lv_uri, {})

        stat_rows.append(
            {
                "attribute_level_uri": lv_uri,
                "attribute_name": meta.get("attribute_name", ""),
                "attribute_group": meta.get("attribute_group", ""),
                "level_name": meta.get("level_name", ""),
                "grid_df": df_count,
                "idf_weight": idf,
            }
        )

    stat_df = pd.DataFrame(stat_rows)

    if len(stat_df) > 0:
        stat_df = (
            stat_df.sort_values(
                ["attribute_group", "attribute_name", "grid_df", "attribute_level_uri"],
                ascending=[True, True, False, True],
            )
            .reset_index(drop=True)
        )

    schema_df = pd.DataFrame(schema_rows)

    return g, stat_df, schema_df






def build_grid_mapping(grid_df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for _, row in grid_df.iterrows():
        gid = safe_str(row[GRID_ID_COL])

        if gid == "":
            continue

        province, city, county = get_admin_parts(row)

        rows.append(
            {
                GRID_ID_COL: gid,
                "grid_uri": str(URIRef(EX[f"Grid_{escape_uri(gid)}"])),
                "region_name": get_region_name(row),
                "province": province,
                "city": city,
                "county": county,
            }
        )

    return pd.DataFrame(rows)


def build_region_mapping(grid_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    seen = set()

    for _, row in grid_df.iterrows():
        province, city, county = get_admin_parts(row)

        items = []
        if province:
            items.append(("Province", province, str(URIRef(EX[f"Province_{escape_uri(province)}"])), ""))
        if city:
            parent = province
            items.append(("City", city, str(URIRef(EX[f"City_{escape_uri(province)}_{escape_uri(city)}"])), parent))
        if county:
            parent = city if city else province
            items.append(("County", county, str(URIRef(EX[f"County_{escape_uri(province)}_{escape_uri(city)}_{escape_uri(county)}"])), parent))

        for level, name, uri, parent in items:
            key = (level, name, uri)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "region_level": level,
                    "region_name": name,
                    "region_uri": uri,
                    "parent_region_name": parent,
                }
            )

    return pd.DataFrame(rows)






def main():
    log("[1/4] 读取网格静态属性表")
    grid_df = load_grid_table()

    log("[2/4] 构建关系优化后的 grid-centric KG")
    g, stat_df, schema_df = build_grid_centric_kg(grid_df)

    log("[3/4] 导出 RDF 与边表")
    g.serialize(destination=str(OUTPUT_TTL), format="turtle")
    g.serialize(destination=str(OUTPUT_NT), format="nt")

    edge_df = pd.DataFrame([asdict(x) for x in EDGE_TABLE])
    edge_df.to_csv(OUTPUT_EDGE_TABLE, index=False, encoding="utf-8-sig")

    entity_keywords = [
        "AdministrativeRegion",
        "Province_",
        "City_",
        "County_",
        "Region_",
        "Grid_",
        "Attribute_",
        "AttributeLevel_",
    ]

    def is_entity_uri(u: str):
        return any(k in u for k in str(u))

    entity_edge_df = edge_df[
        edge_df["src"].apply(is_entity_uri)
        & edge_df["dst"].apply(is_entity_uri)
    ].copy()

    entity_edge_df.to_csv(
        OUTPUT_ENTITY_EDGE_TABLE,
        index=False,
        encoding="utf-8-sig",
    )

    stat_df.to_csv(
        OUTPUT_ATTRLEVEL_STATS,
        index=False,
        encoding="utf-8-sig",
    )

    schema_df.to_csv(
        OUTPUT_ATTRIBUTE_SCHEMA,
        index=False,
        encoding="utf-8-sig",
    )

    log("[4/4] 导出 mapping 与 summary")
    build_grid_mapping(grid_df).to_csv(
        OUTPUT_GRID_MAP,
        index=False,
        encoding="utf-8-sig",
    )

    build_region_mapping(grid_df).to_csv(
        OUTPUT_REGION_MAP,
        index=False,
        encoding="utf-8-sig",
    )

    edge_group_counts = edge_df["edge_group"].value_counts().to_dict() if len(edge_df) else {}

    attribute_fields = [c for c in get_env_attribute_fields() if c in grid_df.columns]
    valid_counts = grid_df[attribute_fields].apply(lambda col: col.map(is_valid_value)).sum(axis=1)
    attribute_count_distribution = {str(int(k)): int(v) for k, v in valid_counts.value_counts().sort_index().items()}
    summary = {
        "version": "relation_optimized_v1",
        "grid_count_by_valid_attribute_count": attribute_count_distribution,
        "num_all_grids": int(grid_df[GRID_ID_COL].nunique()),
        "num_triples": int(len(g)),
        "num_edges_all": int(len(edge_df)),
        "num_entity_only_edges": int(len(entity_edge_df)),
        "num_attribute_levels_with_stats": int(len(stat_df)),
        "used_environment_attribute_fields": [c for c in get_env_attribute_fields() if c in grid_df.columns],
        "excluded_from_attribute_level": sorted(list(EXCLUDED_FROM_ATTRIBUTE_LEVEL)),
        "admin_fields_used_only_for_region_relations": [c for c in ADMIN_FIELDS if c in grid_df.columns],
        "attribute_field_groups": ATTRIBUTE_FIELD_GROUPS,
        "edge_group_counts": edge_group_counts,
        "ontology_layers": {
            "spatial_backbone": ["AdministrativeRegion", "Province", "City", "County", "Grid"],
            "knowledge_backbone": ["Attribute", "AttributeLevel"],
            "main_relations": [
                "locatedInProvince",
                "locatedInCity",
                "locatedInCounty",
                "locatedInRegion",
                "partOfRegion",
                "hasStaticLevel",
                "adjacentTo",
            ],
        },
        "important_note": (
            "省/市/县等行政区划只构建空间定位关系，不再作为 AttributeLevel，"
            "因此不会进入 Type2 可靠负样本筛选中的属性等级权重和属性组合权重。"
        ),
        "outputs": {
            "ttl": str(OUTPUT_TTL),
            "nt": str(OUTPUT_NT),
            "edge_table_all": str(OUTPUT_EDGE_TABLE),
            "entity_only_edges": str(OUTPUT_ENTITY_EDGE_TABLE),
            "grid_mapping": str(OUTPUT_GRID_MAP),
            "region_mapping": str(OUTPUT_REGION_MAP),
            "attribute_level_stats": str(OUTPUT_ATTRLEVEL_STATS),
            "attribute_schema_report": str(OUTPUT_ATTRIBUTE_SCHEMA),
            "summary": str(OUTPUT_SUMMARY),
        },
    }

    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    print("\n🎉 关系优化版基础图谱构建完成！")
    print(f"TTL: {OUTPUT_TTL}")
    print(f"NT: {OUTPUT_NT}")
    print(f"边表: {OUTPUT_EDGE_TABLE}")
    print(f"实体边表: {OUTPUT_ENTITY_EDGE_TABLE}")
    print(f"属性等级统计: {OUTPUT_ATTRLEVEL_STATS}")
    print(f"属性字段审计: {OUTPUT_ATTRIBUTE_SCHEMA}")
    print(f"行政区划映射: {OUTPUT_REGION_MAP}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the grid knowledge graph from static attributes.")
    parser.add_argument("--grid-table", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    configure_paths(args.grid_table, args.output_dir)
    main()
