import json
import os
import numpy as np
import pymysql
from collections import Counter


def _local_index_paths(working_dir: str):
    return (
        os.path.join(working_dir, "vector_index.npy"),
        os.path.join(working_dir, "vector_meta.json"),
    )


def _chroma_paths(working_dir: str):
    return (
        os.path.join(working_dir, "chroma_db"),
        "entity_collection",
    )


def _try_import_chroma():
    try:
        import chromadb  # type: ignore
        return chromadb
    except Exception:
        return None


def _use_mysql() -> bool:
    # Local/offline runs shouldn't require MySQL.
    if os.getenv("LEANRAG_SKIP_MYSQL", "").strip() == "1":
        return False
    if os.getenv("LEANRAG_LOCAL", "").strip() == "1":
        return False
    return True


def _iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _load_entity_parent_map(working_dir: str) -> dict[str, str]:
    """
    Build an entity->parent mapping from the saved `all_entities.json` (jsonl).
    Works for local mode when MySQL is disabled.
    """
    parent_map: dict[str, str] = {}
    all_entities_path = os.path.join(working_dir, "all_entities.json")
    if not os.path.exists(all_entities_path):
        return parent_map
    for row in _iter_jsonl(all_entities_path):
        if isinstance(row, dict):
            name = row.get("entity_name")
            parent = row.get("parent")
            if name:
                parent_map[str(name)] = str(parent) if parent is not None else "root"
            continue
        if isinstance(row, list):
            for item in row:
                if not isinstance(item, dict):
                    continue
                name = item.get("entity_name")
                parent = item.get("parent")
                if name:
                    parent_map[str(name)] = str(parent) if parent is not None else "root"
    return parent_map


def _load_relations_map(working_dir: str) -> dict[tuple[str, str], dict]:
    rel_path = os.path.join(working_dir, "generate_relations.json")
    rels: dict[tuple[str, str], dict] = {}
    if not os.path.exists(rel_path):
        return rels
    for row in _iter_jsonl(rel_path):
        if not isinstance(row, dict):
            continue
        a = row.get("src_tgt")
        b = row.get("tgt_src")
        if a is None or b is None:
            continue
        rels[(str(a), str(b))] = row
    return rels


def _load_community_map(working_dir: str) -> dict[str, tuple]:
    com_path = os.path.join(working_dir, "community.json")
    out: dict[str, tuple] = {}
    if not os.path.exists(com_path):
        return out
    for row in _iter_jsonl(com_path):
        if not isinstance(row, dict):
            continue
        name = row.get("entity_name")
        if not name:
            continue
        out[str(name)] = (row.get("entity_name"), row.get("entity_description"), str(row.get("findings", "")))
    return out

def _try_import_milvus():
    try:
        from pymilvus import MilvusClient  # type: ignore
        return MilvusClient
    except Exception:
        return None


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    if v.ndim == 1:
        n = float(np.linalg.norm(v))
        return v if n == 0 else (v / n)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return v / n
def build_vector_search(data,working_dir):
    """
    Build vector search index.

    Primary: Milvus-lite via pymilvus MilvusClient(uri=.../milvus_demo.db)
    Fallback: pure local NumPy index saved to working_dir/vector_index.npy + vector_meta.json
    """
    # Prefer Chroma if available (as requested).
    chromadb = _try_import_chroma()
    if chromadb is not None:
        chroma_path, collection_name = _chroma_paths(working_dir)
        client = chromadb.PersistentClient(path=chroma_path)
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
        collection = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

        # Flatten data and insert
        ids = []
        embeddings = []
        metadatas = []
        documents = []
        id = 0
        print("dealing data level")
        for level, sublist in enumerate(data):
            if type(sublist) is not list:
                item = sublist
                item_id = id
                id += 1
                vec = np.asarray(item["vector"], dtype=np.float32).reshape(-1).tolist()
                ids.append(str(item_id))
                embeddings.append(vec)
                metadatas.append(
                    {
                        "entity_name": item.get("entity_name"),
                        "parent": item.get("parent"),
                        "level": level,
                        "source_id": item.get("source_id"),
                    }
                )
                documents.append(item.get("description", ""))
            else:
                for item in sublist:
                    item_id = id
                    id += 1
                    vec = np.asarray(item["vector"], dtype=np.float32).reshape(-1).tolist()
                    ids.append(str(item_id))
                    embeddings.append(vec)
                    metadatas.append(
                        {
                            "entity_name": item.get("entity_name"),
                            "parent": item.get("parent"),
                            "level": level,
                            "source_id": item.get("source_id"),
                        }
                    )
                    documents.append(item.get("description", ""))
            print(level)

        # Batch insert
        piece = 256
        for i in range(0, len(ids), piece):
            collection.add(
                ids=ids[i : i + piece],
                embeddings=embeddings[i : i + piece],
                documents=documents[i : i + piece],
                metadatas=metadatas[i : i + piece],
            )
        return

    MilvusClient = _try_import_milvus()
    id=0
    flatten=[]
    print("dealing data level")
    for level,sublist in enumerate(data):
        if type(sublist) is not list:
            item=sublist
            item['id']=id
            id+=1
            item['level']=level
            if len(item['vector'])==1:
                item['vector']=item['vector'][0]
            flatten.append(item)
        else:
            for item in sublist:
                item['id']=id
                id+=1
                item['level']=level
                if len(item['vector'])==1:
                    item['vector']=item['vector'][0]
                flatten.append(item)
        print(level)
        # embedding = emb_text(description)
    if MilvusClient is not None:
        try:
            milvus_client = MilvusClient(uri=f"{working_dir}/milvus_demo.db")
            index_params = milvus_client.prepare_index_params()
            index_params.add_index(
                field_name="dense",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128},
            )
            collection_name = "entity_collection"
            if milvus_client.has_collection(collection_name):
                milvus_client.drop_collection(collection_name)
            milvus_client.create_collection(
                collection_name=collection_name,
                dimension=1024,
                index_params=index_params,
                metric_type="IP",
                consistency_level="Strong",
            )
            piece=10
            for indice in range(len(flatten)//piece +1):
                start = indice * piece
                end = min((indice + 1) * piece, len(flatten))
                data_batch = flatten[start:end]
                milvus_client.insert(collection_name=collection_name, data=data_batch)
            return
        except Exception as e:
            print(f"Milvus index build failed, falling back to local numpy index: {e}")

    # Local fallback index
    vectors = []
    meta = []
    for item in flatten:
        vec = np.asarray(item["vector"], dtype=np.float32)
        vec = vec.reshape(-1)
        vectors.append(vec)
        meta.append(
            {
                "entity_name": item.get("entity_name"),
                "description": item.get("description"),
                "parent": item.get("parent"),
                "level": item.get("level"),
                "source_id": item.get("source_id"),
            }
        )
    X = _l2_normalize(np.vstack(vectors)) if vectors else np.zeros((0, 1024), dtype=np.float32)
    vec_path, meta_path = _local_index_paths(working_dir)
    np.save(vec_path, X)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

def search_vector_search(working_dir,query,topk=10,level_mode=2):
    '''
    level_mode: 0: 原始节点
                1: 聚合节点
                2: 所有节点
    '''
    if level_mode==0:
        filter_filed=" level == 0 "
    elif level_mode==1:
        filter_filed=" level > 0 "
    # elif level_mode==2:
    #     filter_filed=" level < 58736"
    else:
        filter_filed=""
    # Prefer Chroma if available.
    chromadb = _try_import_chroma()
    if chromadb is not None:
        chroma_path, collection_name = _chroma_paths(working_dir)
        client = chromadb.PersistentClient(path=chroma_path)
        collection = client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

        where = None
        if level_mode == 0:
            where = {"level": 0}
        elif level_mode == 1:
            # Chroma supports simple filters; emulate "level > 0" by fetching more and filtering client-side.
            where = None

        res = collection.query(
            query_embeddings=[np.asarray(query, dtype=np.float32).reshape(-1).tolist()],
            n_results=max(topk * 3, topk),
            where=where,
            include=["metadatas", "documents"],
        )

        out = []
        metas = (res.get("metadatas") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        for meta, doc in zip(metas, docs):
            lvl = meta.get("level", 0) if isinstance(meta, dict) else 0
            if level_mode == 1 and (not isinstance(lvl, int) or lvl <= 0):
                continue
            if not isinstance(meta, dict):
                continue
            out.append((meta.get("entity_name"), meta.get("parent"), doc, meta.get("source_id")))
            if len(out) >= topk:
                break
        return out

    MilvusClient = _try_import_milvus()
    if MilvusClient is not None and os.path.exists(f"{working_dir}/milvus_demo.db"):
        try:
            print(f"{working_dir}milvus_demo.db already exists, using it")
            milvus_client = MilvusClient(uri=f"{working_dir}/milvus_demo.db")
            collection_name = "entity_collection"
            search_results = milvus_client.search(
                collection_name=collection_name,
                data=query,
                limit=topk,
                params={"metric_type": "IP", "params": {}},
                filter=filter_filed,
                output_fields=["entity_name", "description","parent","level","source_id"],
            )
            return [
                (i["entity"]["entity_name"], i["entity"]["parent"], i["entity"]["description"], i["entity"]["source_id"])
                for i in search_results[0]
            ]
        except Exception as e:
            print(f"Milvus search failed, falling back to local numpy index: {e}")

    # Local fallback search
    vec_path, meta_path = _local_index_paths(working_dir)
    if not (os.path.exists(vec_path) and os.path.exists(meta_path)):
        raise FileNotFoundError(f"No vector index found in {working_dir}. Run build_vector_search first.")
    X = np.load(vec_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    q = _l2_normalize(np.asarray(query, dtype=np.float32).reshape(-1))
    sims = X @ q if X.size else np.array([], dtype=np.float32)
    order = np.argsort(-sims)[:topk]
    out = []
    for idx in order:
        m = meta[int(idx)]
        lvl = m.get("level", 0)
        if level_mode == 0 and lvl != 0:
            continue
        if level_mode == 1 and lvl <= 0:
            continue
        out.append((m.get("entity_name"), m.get("parent"), m.get("description"), m.get("source_id")))
        if len(out) >= topk:
            break
    return out
def create_db_table_mysql(working_dir):
    if not _use_mysql():
        return
    con = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',  charset='utf8mb4')
    cur=con.cursor()
    dbname=os.path.basename(working_dir)
    
    cur.execute(f"drop database if exists {dbname};")
    cur.execute(f"create database {dbname} character set utf8mb4;")
    
    # 使用库
    cur.execute(f"use {dbname};")
    cur.execute("drop table if exists entities;")
    # 建表
    cur.execute("create table entities\
        (entity_name varchar(500), description varchar(10000),source_id varchar(1000),\
            degree int,parent varchar(1000),level int ,INDEX en(entity_name))character set utf8mb4 COLLATE utf8mb4_unicode_ci;")
    
    cur.execute("drop table if exists relations;")
    cur.execute("create table relations\
        (src_tgt varchar(190),tgt_src varchar(190), description varchar(10000),\
            weight int,level int ,INDEX link(src_tgt,tgt_src))character set utf8mb4 COLLATE utf8mb4_unicode_ci;")
    
    
    cur.execute("drop table if exists communities;")
    cur.execute("create table communities\
        (entity_name varchar(500), entity_description varchar(10000),findings text,INDEX en(entity_name)\
             )character set utf8mb4 COLLATE utf8mb4_unicode_ci ;")
    cur.close()
    con.close()
    
def insert_data_to_mysql(working_dir):
    if not _use_mysql():
        return
    dbname=os.path.basename(working_dir)
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',database=dbname,  charset='utf8mb4')
    cursor = db.cursor()
    
    entity_path=os.path.join(working_dir,"all_entities.json")
    with open(entity_path,"r")as f:
        val=[]
        for level,entitys in enumerate(f):
            local_entity=json.loads(entitys)
            if type(local_entity) is not dict:
                for entity in json.loads(entitys):
                    # entity=json.load(entity_l)
                    
                    entity_name=entity['entity_name']
                    description=entity['description']
                    # if "|Here" in description:
                    #     description=description.split("|Here")[0]
                    source_id="|".join(entity['source_id'].split("|")[:5])
                   
                    degree=entity['degree']
                    parent=entity['parent']
                    val.append((entity_name,description,source_id,degree,parent,level))
            else:
                entity=local_entity
                entity_name=entity['entity_name']
                description=entity['description']
                source_id="|".join(entity['source_id'].split("|")[:5])
                degree=entity['degree']
                parent=entity['parent']
                val.append((entity_name,description,source_id,degree,parent,level))
        sql = "INSERT INTO entities(entity_name, description, source_id, degree,parent,level) VALUES (%s,%s,%s,%s,%s,%s)"
        try:
        # 执行sql语句
            cursor.executemany(sql,tuple(val))
            # 提交到数据库执行
            db.commit()
        except Exception as e:
            # 发生错误时回滚
            db.rollback()
            print(e)
            print("insert entities error")
         
    relation_path=os.path.join(working_dir,"generate_relations.json")
    with open(relation_path,"r")as f:
        val=[]
        for relation_l in f:
            relation=json.loads(relation_l)
            src_tgt=relation['src_tgt']
            tgt_src=relation['tgt_src']
            description=relation['description']
            weight=relation['weight']
            level=relation['level']
            val.append((src_tgt,tgt_src,description,weight,level))
        sql = "INSERT INTO relations(src_tgt, tgt_src, description,  weight,level) VALUES (%s,%s,%s,%s,%s)"
        try:
        # 执行sql语句
            cursor.executemany(sql,tuple(val))
            # 提交到数据库执行
            db.commit()
        except Exception as e:
            # 发生错误时回滚
            db.rollback()
            print(e)
            print("insert relations error")
        
    community_path=os.path.join(working_dir,"community.json")
    with open(community_path,"r")as f:
        val=[]
        for community_l in f:
            community=json.loads(community_l)
            title=community['entity_name']
            summary=community['entity_description']
            findings=str(community['findings'])
           
            val.append((title,summary,findings))
        sql = "INSERT INTO communities(entity_name, entity_description,  findings ) VALUES (%s,%s,%s)"
        try:
        # 执行sql语句
            cursor.executemany(sql,tuple(val))
            # 提交到数据库执行
            db.commit()
        except Exception as e:
            # 发生错误时回滚
            db.rollback()
            print(e)
            print("insert communities error")
def find_tree_root(working_dir,entity):
    if not _use_mysql():
        parent_map = _load_entity_parent_map(working_dir)
        res = [entity]
        seen = set([entity])
        cur = entity
        for _ in range(64):
            parent = parent_map.get(cur)
            if not parent or parent == cur or parent == "root":
                break
            if parent in seen:
                break
            res.append(parent)
            seen.add(parent)
            cur = parent
        return res
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',  charset='utf8mb4')
    res=[entity]
    cursor = db.cursor()
    db_name=os.path.basename(working_dir)
    depth_sql=f"select max(level) from {db_name}.entities"
    cursor.execute(depth_sql)
    depth=cursor.fetchall()[0][0]
    i=0
    while i< depth:
        sql=f"select parent from {db_name}.entities where entity_name=%s "
        cursor.execute(sql,(entity))
        ret=cursor.fetchall()
        i+=1
        if len(ret)==0:
            break
        entity=ret[0][0]
        res.append(entity)
    return res

def find_path(entity1,entity2,working_dir,level,depth=5):
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',  charset='utf8mb4')
    db_name=os.path.basename(working_dir)
    cursor = db.cursor()

    query = f"""
        WITH RECURSIVE path_cte AS (
            SELECT 
                src_tgt,
                tgt_src,
                 CAST(CONCAT(src_tgt, '|', tgt_src) AS CHAR(5000)) AS path,
                1 AS depth
            FROM {db_name}.relations
            WHERE src_tgt = %s
              AND level = %s

            UNION ALL

            SELECT 
                p.src_tgt,
                t.tgt_src,
                CONCAT(p.path, '|', t.tgt_src),
                p.depth + 1
            FROM path_cte p
            JOIN {db_name}.relations t ON p.tgt_src = t.src_tgt
            WHERE NOT FIND_IN_SET(
                  CONVERT(t.tgt_src USING utf8mb4) COLLATE utf8mb4_unicode_ci,
                  CONVERT(p.path USING utf8mb4) COLLATE utf8mb4_unicode_ci
              )
              AND level = %s
              AND p.depth < %s
        )
        SELECT path
        FROM path_cte
        WHERE tgt_src = %s
        ORDER BY depth ASC
        LIMIT 1;
    """
    cursor.execute(query, (entity1,level,level,depth,entity2))
    result = cursor.fetchone()

    if result:
            return result[0].split('|')  # 返回节点列表
    else:
        return None

def search_nodes_link(entity1,entity2,working_dir,level=0):
    if not _use_mysql():
        rels = _load_relations_map(working_dir)
        r = rels.get((entity1, entity2)) or rels.get((entity2, entity1))
        if not r:
            return None
        return (r.get("src_tgt"), r.get("tgt_src"), r.get("description"), r.get("weight", 1), r.get("level", 0))
    # cursor = db.cursor()
    # db_name=os.path.basename(working_dir)
    # sql=f"select * from {db_name}.relations where src_tgt=%s and tgt_src=%s and level=%s"
    # cursor.execute(sql,(entity1,entity2,level))
    # ret=cursor.fetchall()
    # if len(ret)==0:
    #     sql=f"select * from {db_name}.relations where src_tgt=%s and tgt_src=%s and level=%s"
    #     cursor.execute(sql,(entity2,entity1,level))
    #     ret=cursor.fetchall()
    # if len(ret)==0:
    #     return None
    # else:
    #     return ret[0]
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',  charset='utf8mb4')
    cursor = db.cursor()
    db_name=os.path.basename(working_dir)
    sql=f"select * from {db_name}.relations where src_tgt=%s and tgt_src=%s "
    cursor.execute(sql,(entity1,entity2))
    ret=cursor.fetchall()
    if len(ret)==0:
        sql=f"select * from {db_name}.relations where src_tgt=%s and tgt_src=%s "
        cursor.execute(sql,(entity2,entity1))
        ret=cursor.fetchall()
    if len(ret)==0:
        return None
    else:
        return ret[0]
def search_chunks(working_dir,entity_set):
    if not _use_mysql():
        parent_map = _load_entity_parent_map(working_dir)
        # In local mode, source ids are stored on entities; fall back to empty.
        return []
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',  charset='utf8mb4')
    res=[]
    db_name=os.path.basename(working_dir)
    cursor = db.cursor()
    for entity in entity_set:
        if entity=='root':
            continue
        sql=f"select source_id from {db_name}.entities where entity_name=%s "
        cursor.execute(sql,(entity,))
        ret=cursor.fetchall()
        res.append(ret[0])
    return res
def search_nodes(entity_set,working_dir):
    if not _use_mysql():
        # Return empty in local mode; retrieval path uses vector search results directly.
        return []
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',  charset='utf8mb4')
    res=[]
    db_name=os.path.basename(working_dir)
    cursor = db.cursor()
    for entity in entity_set:
        sql=f"select * from {db_name}.entities where entity_name=%s and level=0"
        cursor.execute(sql,(entity,))
        ret=cursor.fetchall()
        res.append(ret[0])
    return res
def get_text_units(working_dir,chunks_set,chunks_file,k=5):
    db_name=os.path.basename(working_dir)
    chunks_list=[]
    for chunks in chunks_set:
        if "|" in chunks:
            temp_chunks=chunks.split("|")
        else:
            temp_chunks=[chunks]
        chunks_list+=temp_chunks
    counter = Counter(chunks_list)

    # 筛选出出现多次的元素
    # duplicates = [item for item, count in counter.items() if count > 2]
    duplicates = [item for item, _ in sorted(
    [(item, count) for item, count in counter.items() if count > 1],
    key=lambda x: x[1],
    reverse=True
        )[:k]]
    if len(duplicates)< k:
        used = set(duplicates)
        for item, _ in counter.items():
            if item not in used:
                duplicates.append(item)
                used.add(item)
            if len(duplicates) == k:
                break
    
    chunks_dict={}
    text_units=""
    with open (chunks_file,'r')as f:
        chunks_dict= json.load(f)
    chunks_dict={item["hash_code"]: item["text"] for item in chunks_dict}
    
    for chunks in duplicates:
        text_units+=chunks_dict[chunks]+"\n"
    return text_units
    
def search_community(entity_name,working_dir):
    if not _use_mysql():
        com = _load_community_map(working_dir)
        return com.get(entity_name, "")
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',  charset='utf8mb4')
    db_name=os.path.basename(working_dir)
    cursor = db.cursor()
    sql=f"select * from {db_name}.communities where entity_name=%s"
    cursor.execute(sql,(entity_name,))
    ret=cursor.fetchall()
    if len(ret)!=0:
        return ret[0]
    else:
        return ""
            # return ret[0]
def insert_origin_relations(working_dir):
    dbname=os.path.basename(working_dir)
    db = pymysql.connect(host='localhost',port=4321, user='root',
                      passwd='123',database=dbname,  charset='utf8mb4')
    cursor = db.cursor()
    # relation_path=os.path.join(f"datasets/{dbname}","relation.jsonl")
    # relation_path=os.path.join(f"/data/zyz/reproduce/HiRAG/eval/datasets/{dbname}/test")
    relation_path=os.path.join(f"hi_ex/{dbname}","relation.jsonl")
    # relation_path=os.path.join(f"32b/{dbname}","relation.jsonl")
    with open(relation_path,"r")as f:
        val=[]
        for relation_l in f:
            relation=json.loads(relation_l)
            src_tgt=relation['src_tgt']
            tgt_src=relation['tgt_src']
            if len(src_tgt)>190 or len(tgt_src)>190:
                print(f"src_tgt or tgt_src too long: {src_tgt} {tgt_src}")
                continue
            description=relation['description']
            weight=relation['weight']
            level=0
            val.append((src_tgt,tgt_src,description,weight,level))
        sql = "INSERT INTO relations(src_tgt, tgt_src, description,  weight,level) VALUES (%s,%s,%s,%s,%s)"
        try:
        # 执行sql语句
            cursor.executemany(sql,tuple(val))
            # 提交到数据库执行
            db.commit()
        except Exception as e:
            # 发生错误时回滚
            db.rollback()
            print(e)
            print("insert relations error")
if __name__ == "__main__":
    working_dir='exp/compare_hirag_opt1_commonkg_32b/mix'
    # build_vector_search()
    # search_vector_search()
    create_db_table_mysql(working_dir)
    insert_data_to_mysql(working_dir)
    insert_origin_relations(working_dir)
    # print(find_tree_root(working_dir,'Policies'))
    # print(search_nodes_link('Innovation Policy Network','document',working_dir,0))
    # from query_graph import embedding
    # topk=200
    # query=embedding("mary")
    # milvus_client = MilvusClient(uri=f"/cpfs04/user/zhangyaoze/workspace/trag/ttt/milvus_demo.db")
    # collection_name = "entity_collection"
    # # query_embedding = emb_text(query)
    # search_results = milvus_client.search(
    #     collection_name=collection_name,
    #     data=query,
    #     limit=topk,
    #     filter=' level ==1 ',
    #     params={"metric_type": "L2", "params": {}},
    #     output_fields=["entity_name", "description","vector","level"],
    # )
    # print(len(search_results[0]))
    # for entity in search_results[0]:
    #     if entity['entity']['level']!=1:
    #         print(entity)
        
    # search_results2 = milvus_client.search(
    #     collection_name=collection_name,
    #     data=[vec],
    #     limit=topk,
    #     params={"metric_type": "L2", "params": {}},
    #     output_fields=["entity_name", "description","vector"],
    # )
    # recall=search_results2[0][0]['entity']['vector']
    # print(recall==vec)