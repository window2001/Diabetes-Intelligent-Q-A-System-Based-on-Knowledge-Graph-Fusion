from py2neo import Graph, Node, Relationship
import csv

class CSVImporter:
    def __init__(self, uri, user, password):
        self.graph = Graph(uri, auth=(user, password))

    def import_csv(self, csv_file):
        existing_nodes = set()  # 用于存储已创建的节点名称

        with open(csv_file, 'r', encoding='utf-8') as file:
            reader = csv.reader(file)
            next(reader)  # 跳过标题行(若CSV有标题)
            for row_number, row in enumerate(reader, start=2):
                # row: [entity1_name, entity1_type, relation_type, entity2_name, entity2_type]
                entity1_name = row[0]
                entity1_type = row[1]
                relation_type = row[2]
                entity2_name = row[3]
                entity2_type = row[4]

                # 创建/获取节点
                entity1 = self.get_or_create_node(entity1_type, entity1_name, existing_nodes)
                entity2 = self.get_or_create_node(entity2_type, entity2_name, existing_nodes)

                if entity1 is None or entity2 is None:
                    print(f"Error creating nodes at line {row_number}: {row}")
                    continue

                # 创建关系
                rel = Relationship(entity1, relation_type, entity2)
                self.graph.create(rel)

    def get_or_create_node(self, node_type, node_name, existing_nodes):
        if not node_name or not node_type:
            print(f"Invalid node type/name: type={node_type}, name={node_name}")
            return None

        if node_name not in existing_nodes:
            try:
                node = self.graph.nodes.match(node_type, name=node_name).first()
                if node is None:
                    node = Node(node_type, name=node_name)
                    self.graph.create(node)
                    existing_nodes.add(node_name)
                    print(f"Created new node: {node_type} - {node_name}")
                else:
                    print(f"Node found in DB: {node_type} - {node_name}")
                return node
            except Exception as e:
                print(f"Error in node {node_name} (type {node_type}): {e}")
                return None
        else:
            return self.graph.nodes.match(node_type, name=node_name).first()


# 用法示例
if __name__ == "__main__":
    csv_importer = CSVImporter('bolt://localhost:7687', 'neo4j', '123123qwe')
    csv_importer.import_csv('data_1.csv')
    print("CSV import finished!")
