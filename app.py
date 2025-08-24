import streamlit as st
import os
import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import hashlib
import time
from typing import List, Tuple
from openai import OpenAI
from py2neo import Graph
import streamlit.components.v1 as components
import pyvis.network as net

from langchain.document_loaders import DirectoryLoader
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma

# Set page config
st.set_page_config(
    page_title="Medical QA System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========== API Keys & Model Configuration ==========
# 直接在代码中设置配置（替代.streamlit/secrets.toml）
# GPT-4o for natural language to triples conversion
GPT4O_API_KEY = "sk-NvGQAFQ1zgsXkod1Da9fCa1e3cBa44D5B7EdF4F0E51f1b86"
GPT4O_BASE_URL = "https://api.gptapi.us/v1/chat/completions"

# Qwen for final answer generation
QWEN_API_KEY = "sk-59078b9cd8a0405eb6e7078877b93b0c"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen2.5-7b-instruct-1m"

# Neo4j Configuration
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "123123qwe"

# Document and Model Paths
DOCUMENT_DIR = "./documents"
EMBEDDINGS_MODEL_PATH = "/root/autodl-tmp/bge-large-zh-v1.5"

# Default admin password hash (password is "admin")
DEFAULT_PASSWORD_HASH = "8c6976e5b5410415bde908bd4dee15dfb167a9c873fc4bb8a81f6f2ab448a918"

# ========== 关系类型集合 ==========
RELATIONSHIP_TYPES = [
    "Concomitant", "Cause", "Others", "Prevention", "Treatment",
    "LocationRelation", "Association", "Lifestyle", "Worsen", "TestRelation",
    "Improve", "Symptom", "Comparison", "Outcome", "Condition", "Improvement",
    "DateTime", "Procedure", "Test", "Person", "Recommendation", "Numeric",
    "Impact", "Influence", "Monitoring", "Effect", "Classification", "Detection",
    "Symptoms", "Check", "Surveillance", "Include", "Alliance", "Diet", "Anatomy",
    "Severity", "Requirement", "Advice", "Diagnostic", "Feedback", "Impossible",
    "Exist", "Disprove", "Action", "Mechanism", "Nutrition", "Device", "Assocation",
    "Disease", "Management", "Drug", "Prevent"
]

# ========== Authentication Functions ==========
def make_hash(password):
    return hashlib.sha256(str.encode(password)).hexdigest()

def check_password():
    """Returns `True` if the user had the correct password."""
    # Initialize registered users if not in session state
    if "registered_users" not in st.session_state:
        st.session_state.registered_users = {
            "admin": DEFAULT_PASSWORD_HASH  # Default user
        }
    
    def password_entered():
        """Check if password entered is correct"""
        if st.session_state["username"] in st.session_state.registered_users:
            stored_hash = st.session_state.registered_users[st.session_state["username"]]
            if make_hash(st.session_state["password"]) == stored_hash:
                st.session_state["password_correct"] = True
                st.session_state["current_user"] = st.session_state["username"]
                del st.session_state["password"]  # Don't store the password
            else:
                st.session_state["password_correct"] = False
        else:
            st.session_state["password_correct"] = False

    def register_user():
        """Register a new user"""
        if st.session_state["new_username"] in st.session_state.registered_users:
            st.session_state["registration_error"] = "用户名已存在，请选择另一个用户名"
            return
            
        if st.session_state["new_password"] != st.session_state["confirm_password"]:
            st.session_state["registration_error"] = "两次密码输入不一致"
            return
            
        st.session_state.registered_users[st.session_state["new_username"]] = make_hash(st.session_state["new_password"])
        st.session_state["registration_success"] = True
        
        # Clear registration form
        del st.session_state["new_username"]
        del st.session_state["new_password"]
        del st.session_state["confirm_password"]

    # Return True if the password is validated
    if st.session_state.get("password_correct", False):
        return True

    # Show input for password
    st.title("糖尿病问答系统")
    
    tab1, tab2 = st.tabs(["登录", "注册"])
    
    with tab1:
        st.subheader("用户登录")
        st.text_input("用户名", key="username")
        st.text_input("密码", type="password", key="password")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            st.button("登录", on_click=password_entered)
        
        if "password_correct" in st.session_state:
            if not st.session_state["password_correct"]:
                st.error("用户名或密码不正确")
    
    with tab2:
        st.subheader("新用户注册")
        st.text_input("设置用户名", key="new_username")
        st.text_input("设置密码", type="password", key="new_password")
        st.text_input("确认密码", type="password", key="confirm_password")
        
        col1, col2 = st.columns([1, 3])
        with col1:
            st.button("注册", on_click=register_user)
        
        if "registration_error" in st.session_state:
            st.error(st.session_state["registration_error"])
            del st.session_state["registration_error"]
            
        if "registration_success" in st.session_state and st.session_state["registration_success"]:
            st.success("注册成功，请返回登录页面登录")
            del st.session_state["registration_success"]
    
    return False

# ========== Neo4j Knowledge Graph Search ==========
class KnowledgeGraphSearch:
    """
    用于 Neo4j 查询的类。包含基本的三元组搜索方式。
    """
    def __init__(self, uri, user, password):
        try:
            self.graph = Graph(uri, auth=(user, password))
            self.available = True
        except Exception as e:
            st.error(f"Neo4j 连接错误: {e}")
            self.available = False
            self.graph = None

    def search_by_entity(self, entity_name):
        if not self.available:
            return []
        query = """
        MATCH (e1)-[r]->(e2)
        WHERE e1.name = $entity_name OR e2.name = $entity_name
        RETURN e1.name AS entity1, type(r) AS relationship, e2.name AS entity2
        """
        results = self.graph.run(query, entity_name=entity_name)
        return [(row["entity1"], row["relationship"], row["entity2"]) for row in results]

    def search_by_relationship(self, relationship_type):
        if not self.available:
            return []
        query = """
        MATCH (e1)-[r]->(e2)
        WHERE type(r) = $relationship_type
        RETURN e1.name AS entity1, type(r) AS relationship, e2.name AS entity2
        """
        results = self.graph.run(query, relationship_type=relationship_type)
        return [(row["entity1"], row["relationship"], row["entity2"]) for row in results]

    def search_by_entity_and_relationship(self, entity_name, relationship_type):
        if not self.available:
            return []
        query = """
        MATCH (e1)-[r]->(e2)
        WHERE (e1.name = $entity_name OR e2.name = $entity_name)
          AND type(r) = $relationship_type
        RETURN e1.name AS entity1, type(r) AS relationship, e2.name AS entity2
        """
        results = self.graph.run(
            query,
            entity_name=entity_name,
            relationship_type=relationship_type
        )
        return [(row["entity1"], row["relationship"], row["entity2"]) for row in results]
    
    def get_all_nodes_and_relationships(self, limit=100):
        if not self.available:
            return []
        query = """
        MATCH (e1)-[r]->(e2)
        RETURN e1.name AS entity1, type(r) AS relationship, e2.name AS entity2
        LIMIT $limit
        """
        results = self.graph.run(query, limit=limit)
        return [(row["entity1"], row["relationship"], row["entity2"]) for row in results]
    
    def add_triple(self, entity1, relationship, entity2):
        """
        添加一个三元组到知识图谱中
        """
        if not self.available:
            return False
        
        try:
            # 创建或获取节点
            query = """
            MERGE (e1:Entity {name: $entity1})
            MERGE (e2:Entity {name: $entity2})
            WITH e1, e2
            CALL apoc.create.relationship(e1, $relationship, {}, e2)
            YIELD rel
            RETURN e1.name AS entity1, type(rel) AS relationship, e2.name AS entity2
            """
            
            # 如果你的Neo4j没有安装APOC插件，可以用下面这个简单的查询替代（但它不能动态创建关系类型）
            # query = """
            # MERGE (e1:Entity {name: $entity1})
            # MERGE (e2:Entity {name: $entity2})
            # MERGE (e1)-[r:`{relationship}`]->(e2)
            # RETURN e1.name AS entity1, type(r) AS relationship, e2.name AS entity2
            # """
            
            self.graph.run(query, entity1=entity1, entity2=entity2, relationship=relationship)
            return True
        except Exception as e:
            st.error(f"添加三元组时出错: {e}")
            return False

# ========== LLM Query Processor ==========
class LLMQueryProcessor:
    """
    使用大模型解析用户的自然语言问题，提取 (entity, relationship)。
    然后调用 KnowledgeGraphSearch 进行查询。
    """
    def __init__(self, kg_search: KnowledgeGraphSearch):
        self.kg_search = kg_search
        self.client = OpenAI(api_key=GPT4O_API_KEY, base_url=GPT4O_BASE_URL)

    def parse_query_with_llm(self, query_text):
        """
        调用大模型对 query_text 进行解析，返回 (entity, relationship)。
        强制大模型从给定的关系列表中选择关系类型。
        """
        prompt = f"""
        你是一个能够理解中文问题并识别实体和关系类型的助手。
        下面是所有可用的关系类型(只能从其中选择):
        {RELATIONSHIP_TYPES}
        
        给定用户的问题，识别出:
          "entity": (要查询的实体)
          "relationship": (从上面列表里选)
        
        用户的问题: {query_text}
        
        如果无法识别某个字段，就返回 None。
        
        请直接用 JSON 格式返回，不要使用markdown格式或代码块，不要使用三个反引号。例如:
        {{"entity": "糖尿病", "relationship": "Cause"}}
        """
        llm_answer = "{}"
        try:
            with st.spinner("分析问题中..."):
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": "你是一个专业的中文知识图谱问答助手。请直接返回JSON，不要使用markdown格式或代码块。"},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0
                )
                llm_answer = response.choices[0].message.content.strip()
        except Exception as e:
            st.error(f"LLM 处理错误: {e}")

        # 保存原始回答用于显示
        original_answer = llm_answer
        
        entity, relationship = None, None
        # 尝试清理并解析JSON
        try:
            # 检查是否包含代码块格式，如果有则提取内部内容
            if "```json" in llm_answer and "```" in llm_answer:
                json_parts = llm_answer.split("```json")
                if len(json_parts) > 1:
                    json_content = json_parts[1].split("```")[0].strip()
                    llm_answer = json_content
            elif "```" in llm_answer:
                # 处理没有指定语言的代码块
                json_parts = llm_answer.split("```")
                if len(json_parts) > 1:
                    llm_answer = json_parts[1].strip()
                    
            # 尝试解析清理后的JSON
            parsed = json.loads(llm_answer)
            entity = parsed.get("entity")
            relationship = parsed.get("relationship")
        except json.JSONDecodeError as e:
            st.error(f"LLM 返回的JSON格式不正确: {e}")
            st.code(llm_answer, language="")

        # 如果解析得到的 relationship 不在列表中，则重置为 "Others"
        if relationship and relationship not in RELATIONSHIP_TYPES:
            relationship = "Others"

        return entity, relationship, original_answer

    def process_query(self, query_text):
        """
        1. 使用 parse_query_with_llm 获取 (entity, relationship)
        2. 据此调用 KnowledgeGraphSearch
        3. 返回三元组列表和解析结果
        """
        entity, relationship, llm_response = self.parse_query_with_llm(query_text)
        
        results = []
        if entity and relationship:
            with st.spinner(f"搜索实体 '{entity}' 和关系 '{relationship}'..."):
                results = self.kg_search.search_by_entity_and_relationship(entity, relationship)
        elif entity:
            with st.spinner(f"搜索实体 '{entity}'..."):
                results = self.kg_search.search_by_entity(entity)
        elif relationship:
            with st.spinner(f"搜索关系 '{relationship}'..."):
                results = self.kg_search.search_by_relationship(relationship)
        
        return results, entity, relationship, llm_response

# ========== Vector Store Functions ==========
@st.cache_resource
def get_vector_db():
    """Initialize the vector database for RAG"""
    vector_store_dir = "VectorStore"
    
    if not os.path.exists(vector_store_dir):
        with st.spinner("初始化向量数据库，这可能需要一些时间..."):
            # 检查文档目录是否存在
            if not os.path.exists(DOCUMENT_DIR):
                st.warning(f"文档目录 {DOCUMENT_DIR} 不存在，创建空目录")
                os.makedirs(DOCUMENT_DIR, exist_ok=True)
                
            try:
                docs = DirectoryLoader(DOCUMENT_DIR).load()
                splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                chunked_docs = splitter.split_documents(docs)
                
                embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_PATH)
                db = Chroma.from_documents(chunked_docs, embeddings, persist_directory=vector_store_dir)
                db.persist()
            except Exception as e:
                st.error(f"创建向量数据库时出错: {e}")
                # 返回None，表示没有向量数据库
                return None
    else:
        try:
            embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_PATH)
            db = Chroma(persist_directory=vector_store_dir, embedding_function=embeddings)
        except Exception as e:
            st.error(f"加载向量数据库时出错: {e}")
            return None
    
    return db

@st.cache_resource
def get_kg_search():
    """Initialize the Neo4j connection"""
    return KnowledgeGraphSearch(
        uri=NEO4J_URI,
        user=NEO4J_USER,
        password=NEO4J_PASSWORD
    )

@st.cache_resource
def get_llm_processor():
    """Initialize the LLM Query Processor"""
    kg_search = get_kg_search()
    return LLMQueryProcessor(kg_search)

# ========== Final Answer Generation ==========
def generate_final_answer(user_query, kg_results, rag_docs=None):
    """
    利用大模型生成最终回答。
    基于知识图谱结果和RAG检索结果。
    """
    try:
        client = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
        
        # 格式化KG结果
        kg_text = "\n".join([f"{s[0]} -[{s[1]}]-> {s[2]}" for s in kg_results]) if kg_results else "无知识图谱结果。"
        
        # 格式化RAG结果
        if rag_docs:
            rag_text = "\n".join([doc.page_content for doc in rag_docs])
        else:
            rag_text = "无检索结果。"
        
        prompt = f"""
你是一位专业的医学问答助手。以下是从知识图谱和向量检索中得到的信息：

[知识图谱检索结果]
{kg_text}

[检索式文档内容]
{rag_text}

用户问题：{user_query}

回答要求：
- 专业性：必须准确理解问题，结合可用知识，为用户提供合理解释和建议。
- 安全性：必须提供科学准确的信息，如无法确定请说明，拒绝危险性建议或误导。
"""

        with st.spinner("生成回答中..."):
            response = client.chat.completions.create(
                model=QWEN_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业且谨慎的医学问答助手。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7
            )
        
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        st.error(f"生成回答时出错: {e}")
        return "抱歉，回答生成失败。请重试或联系管理员。"

# ========== Knowledge Graph Visualization ==========
def visualize_knowledge_graph(kg_results):
    """Create a visualization of the knowledge graph results"""
    if not kg_results:
        return "没有可视化的知识图谱数据。"
    
    # Create network graph
    G = nx.DiGraph()
    
    # Add nodes and edges
    for source, relation, target in kg_results:
        G.add_node(source)
        G.add_node(target)
        G.add_edge(source, target, label=relation)
    
    # Create pyvis network
    network = net.Network(height="500px", width="100%", directed=True, notebook=False)
    network.barnes_hut(gravity=-10000, central_gravity=0.3)
    
    # Add nodes
    for node in G.nodes():
        network.add_node(node, label=node, title=node, font={"size": 20})
    
    # Add edges
    for edge in G.edges(data=True):
        source, target, attr = edge
        network.add_edge(source, target, title=attr['label'], label=attr['label'])
    
    # Save and return HTML
    vis_file = f"kg_visualization_{int(time.time())}.html"
    network.save_graph(vis_file)
    
    with open(vis_file, 'r', encoding='utf-8') as f:
        html_string = f.read()
    
    os.remove(vis_file)  # Clean up
    return html_string

# ========== Initialize Session State ==========
def init_session_state():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    if "current_user" not in st.session_state:
        st.session_state.current_user = None
    
    if "kg_add_mode" not in st.session_state:
        st.session_state.kg_add_mode = False
    
    if "process_details" not in st.session_state:
        st.session_state.process_details = {}

# ========== Main Application ==========
def main():
    init_session_state()
    
    # Render sidebar
    with st.sidebar:
        st.title("糖尿病问答系统")
        st.write(f"欢迎，{st.session_state.current_user}！")
        
        # Log out button
        if st.button("退出登录"):
            st.session_state["password_correct"] = False
            st.experimental_rerun()
        
        # About section
        st.markdown("---")
        st.markdown("### 关于")
        st.info("本应用使用知识图谱、检索增强生成和大型语言模型提供医学问答服务。")
        
        # Settings
        st.markdown("### 设置")
        if st.checkbox("自动添加新知识到图谱", value=st.session_state.kg_add_mode):
            st.session_state.kg_add_mode = True
            st.success("已启用自动添加功能")
        else:
            st.session_state.kg_add_mode = False

    # Main content
    st.title("糖尿病问答系统")
    
    # Tabs
    tab1, tab2 = st.tabs(["对话", "知识图谱"])
    
    with tab1:
        # Display chat messages
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Display additional info for assistant messages
                if message["role"] == "assistant" and "details" in message:
                    with st.expander("查看知识来源"):
                        st.subheader("解析结果")
                        if "nl_parsing" in message["details"]:
                            st.code(message["details"]["nl_parsing"], language="json")
                        
                        if "entity" in message["details"] or "relationship" in message["details"]:
                            st.write(f"实体: {message['details'].get('entity', '无')} | 关系: {message['details'].get('relationship', '无')}")
                        
                        st.subheader("知识图谱结果")
                        if message["details"]["kg_results"]:
                            df = pd.DataFrame(message["details"]["kg_results"], 
                                              columns=["实体1", "关系", "实体2"])
                            st.dataframe(df)
                        else:
                            st.write("无知识图谱结果。")
                            
                        st.subheader("检索文档")
                        if message["details"]["rag_docs"]:
                            for i, doc in enumerate(message["details"]["rag_docs"]):
                                st.markdown(f"**文档 {i+1}**")
                                st.write(doc)
                        else:
                            st.write("无相关文档。")
        
        # Chat input
        if prompt := st.chat_input("请输入您的医学问题..."):
            # Add user message to chat
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Process the query with LLM parser
            llm_processor = get_llm_processor()
            kg_results, entity, relationship, nl_parsing = llm_processor.process_query(prompt)
            
            # Get RAG results if vector db is available
            rag_docs = []
            db = get_vector_db()
            if db is not None:
                with st.spinner("检索相关文档..."):
                    rag_docs = db.similarity_search(prompt, k=3)
            
            # Generate the final answer
            answer = generate_final_answer(prompt, kg_results, rag_docs)
            
            # Display assistant response
            with st.chat_message("assistant"):
                st.markdown(answer)
                
                # Add details to expandable section
                with st.expander("查看知识来源"):
                    st.subheader("解析结果")
                    st.code(nl_parsing, language="json")
                    st.write(f"实体: {entity or '无'} | 关系: {relationship or '无'}")
                    
                    st.subheader("知识图谱结果")
                    if kg_results:
                        df = pd.DataFrame(kg_results, columns=["实体1", "关系", "实体2"])
                        st.dataframe(df)
                    else:
                        st.write("无知识图谱结果。")
                        
                    st.subheader("检索文档")
                    if rag_docs:
                        for i, doc in enumerate(rag_docs):
                            st.markdown(f"**文档 {i+1}**")
                            st.write(doc.page_content)
                    else:
                        st.write("无相关文档。")
            
            # Add assistant message to chat history
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": answer,
                "details": {
                    "kg_results": kg_results,
                    "rag_docs": [doc.page_content for doc in rag_docs] if rag_docs else [],
                    "entity": entity,
                    "relationship": relationship,
                    "nl_parsing": nl_parsing
                }
            })
            
            # 如果启用了自动添加，且找到了实体和关系但没有KG结果，就添加到KG中
            if (st.session_state.kg_add_mode and 
                entity and relationship and not kg_results):
                
                kg_search = get_kg_search()
                # 我们需要一个新的实体作为关系的另一端
                # 这里简单处理，从RAG文档中提取第一个句子作为相关实体
                target_entity = None
                if rag_docs and len(rag_docs) > 0:
                    first_doc = rag_docs[0].page_content
                    # 简单分句并取第一句
                    sentences = first_doc.split('。')
                    if sentences and len(sentences[0]) > 5:
                        target_entity = sentences[0][:10] + "..."  # 取前10个字符，避免太长
                
                if not target_entity:
                    target_entity = f"{entity}的相关信息"
                
                # 添加到KG
                success = kg_search.add_triple(entity, relationship, target_entity)
                if success:
                    st.info(f"已自动将新知识添加到图谱: {entity} -[{relationship}]-> {target_entity}")
    
    with tab2:
        st.header("知识图谱浏览器")
        
        # 添加三元组功能
        with st.expander("添加新的知识"):
            col1, col2, col3 = st.columns(3)
            with col1:
                new_entity1 = st.text_input("实体1")
            with col2:
                new_relation = st.selectbox("关系", RELATIONSHIP_TYPES)
            with col3:
                new_entity2 = st.text_input("实体2")
            
            if st.button("添加到知识图谱") and new_entity1 and new_relation and new_entity2:
                kg_search = get_kg_search()
                success = kg_search.add_triple(new_entity1, new_relation, new_entity2)
                if success:
                    st.success(f"成功添加: {new_entity1} -[{new_relation}]-> {new_entity2}")
                else:
                    st.error("添加失败")
        
        # Entity search
        entity_search = st.text_input("搜索实体:")
        if st.button("搜索") and entity_search:
            kg_search = get_kg_search()
            results = kg_search.search_by_entity(entity_search)
            
            if results:
                st.success(f"为 '{entity_search}' 找到 {len(results)} 个关系")
                
                # Display as table
                df = pd.DataFrame(results, columns=["实体1", "关系", "实体2"])
                st.dataframe(df)
                
                # Visualize
                st.subheader("知识图谱可视化")
                html_string = visualize_knowledge_graph(results)
                components.html(html_string, height=600)
            else:
                st.warning(f"未找到与 '{entity_search}' 相关的结果")
        
        # Option to view full graph
        if st.button("查看知识图谱示例"):
            kg_search = get_kg_search()
            with st.spinner("加载知识图谱示例..."):
                results = kg_search.get_all_nodes_and_relationships(limit=100)
                
                if results:
                    st.success(f"显示知识图谱中的 {len(results)} 个关系")
                    
                    # Display as table
                    df = pd.DataFrame(results, columns=["实体1", "关系", "实体2"])
                    st.dataframe(df)
                    
                    # Visualize
                    st.subheader("知识图谱可视化")
                    html_string = visualize_knowledge_graph(results)
                    components.html(html_string, height=600)
                else:
                    st.error("知识图谱中未找到关系")

# Run the app
if not check_password():
    st.stop()  # Don't run the app if password check fails
else:
    main()