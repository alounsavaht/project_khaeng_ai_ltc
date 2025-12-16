# -*- coding: utf-8 -*-
"""
🌟 RAG System for LTC Call Center AI - ລະບົບ RAG ຂັ້ນສູງ
Retrieval-Augmented Generation ສຳລັບຕອບໂຈດລູກຄ້າດ້ວຍຂໍ້ມູນຈາກ Database ຢ່າງສົມບູນແບບ

ຄວາມສາມາດ:
1. ດຶງ Schema ທຸກຕາຕະລາງຈາກ ltcdatabase ແລະ datamart ອັດຕະໂນມັດ
2. ວິເຄາະຄຳຖາມລູກຄ້າ ແລະ ຊອກຫາຕາຕະລາງທີ່ກ່ຽວຂ້ອງ
3. ສ້າງ SQL Query ອັດສະລິຍະໂດຍອັດຕະໂນມັດ
4. ປະສານກັບ AI Model ເພື່ອສ້າງຄຳຕອບທີ່ດີທີ່ສຸດ

Author: LTC AI Team
Date: December 2025
"""

import clickhouse_connect
import json
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
import re
from datetime import datetime

# ════════════════════════════════════════════════════════════════════
# 📊 DATABASE CONFIGURATION
# ════════════════════════════════════════════════════════════════════

CLICKHOUSE_CONFIG = {
    'host': '172.28.27.38',
    'port': 8123,
    'username': 'default',
    'password': 'Analy@2025LTC',
}

TARGET_DATABASES = ['ltcdatabase', 'datamart']

# ════════════════════════════════════════════════════════════════════
# 📋 DATA STRUCTURES
# ════════════════════════════════════════════════════════════════════

@dataclass
class ColumnInfo:
    """ຂໍ້ມູນຂອງແຕ່ລະ Column"""
    name: str
    data_type: str
    is_nullable: bool
    default_value: Optional[str] = None
    comment: Optional[str] = None

@dataclass
class TableInfo:
    """ຂໍ້ມູນຂອງແຕ່ລະຕາຕະລາງ"""
    database: str
    table_name: str
    columns: List[ColumnInfo]
    total_rows: int = 0
    comment: Optional[str] = None
    
    def get_column_names(self) -> List[str]:
        """ດຶງລາຍຊື່ column ທັງໝົດ"""
        return [col.name for col in self.columns]
    
    def to_dict(self) -> Dict[str, Any]:
        """ແປງເປັນ dictionary"""
        return {
            'database': self.database,
            'table_name': self.table_name,
            'columns': [
                {
                    'name': col.name,
                    'type': col.data_type,
                    'nullable': col.is_nullable,
                    'comment': col.comment
                } for col in self.columns
            ],
            'total_rows': self.total_rows,
            'comment': self.comment
        }

@dataclass
class SchemaKnowledge:
    """ຄວາມຮູ້ທັງໝົດກ່ຽວກັບ Database Schema"""
    tables: Dict[str, TableInfo]  # key: "database.table_name"
    last_updated: datetime
    
    def get_table_by_name(self, table_name: str, database: str = None) -> Optional[TableInfo]:
        """ຊອກຫາຕາຕະລາງຕາມຊື່"""
        if database:
            key = f"{database}.{table_name}"
            return self.tables.get(key)
        else:
            # ຊອກຫາໃນທຸກ database
            for key, table in self.tables.items():
                if table.table_name.lower() == table_name.lower():
                    return table
        return None
    
    def search_tables_by_keyword(self, keyword: str) -> List[TableInfo]:
        """ຊອກຫາຕາຕະລາງທີ່ກ່ຽວຂ້ອງກັບຄຳສຳຄັນ"""
        keyword = keyword.lower()
        results = []
        
        for table in self.tables.values():
            # ຊອກໃນຊື່ຕາຕະລາງ
            if keyword in table.table_name.lower():
                results.append(table)
                continue
            
            # ຊອກໃນຊື່ column
            for col in table.columns:
                if keyword in col.name.lower():
                    results.append(table)
                    break
        
        return results

# ════════════════════════════════════════════════════════════════════
# 🔍 SCHEMA DISCOVERY ENGINE
# ════════════════════════════════════════════════════════════════════

class SchemaDiscoveryEngine:
    """
    ເຄື່ອງຈັກຄົ້ນຫາ Schema - ດຶງຂໍ້ມູນໂຄງສ້າງຂອງທຸກຕາຕະລາງໃນ Database
    """
    
    def __init__(self):
        self.client = None
        self.schema_cache: Optional[SchemaKnowledge] = None
    
    def connect(self):
        """ເຊື່ອມຕໍ່ກັບ ClickHouse"""
        try:
            self.client = clickhouse_connect.get_client(**CLICKHOUSE_CONFIG)
            print("✓ ເຊື່ອມຕໍ່ ClickHouse ສຳເລັດ")
            return True
        except Exception as e:
            print(f"✗ ເກີດຂໍ້ຜິດພາດໃນການເຊື່ອມຕໍ່: {e}")
            return False
    
    def discover_all_schemas(self, force_refresh: bool = False) -> SchemaKnowledge:
        """
        ດຶງ Schema ທຸກຕາຕະລາງຈາກທຸກ Database
        
        Args:
            force_refresh: ບັງຄັບດຶງໃໝ່ ທັງທີ່ມີ cache ຢູ່ແລ້ວ
        
        Returns:
            SchemaKnowledge: ຂໍ້ມູນທັງໝົດກ່ຽວກັບ Schema
        """
        # ຖ້າມີ cache ແລະບໍ່ບັງຄັບ refresh
        if self.schema_cache and not force_refresh:
            print("✓ ໃຊ້ Schema Cache ທີ່ມີຢູ່ແລ້ວ")
            return self.schema_cache
        
        if not self.client:
            if not self.connect():
                raise Exception("ບໍ່ສາມາດເຊື່ອມຕໍ່ກັບ Database ໄດ້")
        
        print("\n" + "="*70)
        print("🔍 ເລີ່ມຕົ້ນການຄົ້ນຫາ Database Schema...")
        print("="*70)
        
        all_tables = {}
        
        for database in TARGET_DATABASES:
            print(f"\n📚 ກຳລັງສະແກນ Database: {database}")
            tables = self._discover_database_tables(database)
            
            for table in tables:
                key = f"{database}.{table.table_name}"
                all_tables[key] = table
                print(f"  ✓ {table.table_name}: {len(table.columns)} columns, {table.total_rows:,} rows")
        
        # ສ້າງ SchemaKnowledge
        self.schema_cache = SchemaKnowledge(
            tables=all_tables,
            last_updated=datetime.now()
        )
        
        print(f"\n✅ ສຳເລັດ! ພົບທັງໝົດ {len(all_tables)} ຕາຕະລາງ")
        print("="*70 + "\n")
        
        return self.schema_cache
    
    def _discover_database_tables(self, database: str) -> List[TableInfo]:
        """ດຶງລາຍການຕາຕະລາງທັງໝົດໃນ 1 database"""
        try:
            # ດຶງລາຍຊື່ຕາຕະລາງທັງໝົດ
            query = f"""
            SELECT name 
            FROM system.tables 
            WHERE database = '{database}'
            AND engine NOT IN ('View', 'MaterializedView')
            ORDER BY name
            """
            
            result = self.client.query(query)
            table_names = [row[0] for row in result.result_rows]
            
            # ດຶງລາຍລະອຽດແຕ່ລະຕາຕະລາງ
            tables = []
            for table_name in table_names:
                try:
                    table_info = self._get_table_info(database, table_name)
                    if table_info:
                        tables.append(table_info)
                except Exception as e:
                    print(f"    ⚠️  ຂ້າມ {table_name}: {str(e)[:50]}")
            
            return tables
            
        except Exception as e:
            print(f"  ✗ ເກີດຂໍ້ຜິດພາດໃນການສະແກນ {database}: {e}")
            return []
    
    def _get_table_info(self, database: str, table_name: str) -> Optional[TableInfo]:
        """ດຶງຂໍ້ມູນລະອຽດຂອງຕາຕະລາງ"""
        try:
            # ດຶງຂໍ້ມູນ columns
            query = f"""
            SELECT 
                name,
                type,
                default_kind,
                default_expression,
                comment
            FROM system.columns
            WHERE database = '{database}' AND table = '{table_name}'
            ORDER BY position
            """
            
            result = self.client.query(query)
            
            columns = []
            for row in result.result_rows:
                col_name, col_type, default_kind, default_expr, comment = row
                
                columns.append(ColumnInfo(
                    name=col_name,
                    data_type=col_type,
                    is_nullable='Nullable' in col_type,
                    default_value=default_expr if default_kind else None,
                    comment=comment if comment else None
                ))
            
            # ດຶງຈຳນວນ rows (ຈຳກັດເວລາ 2 ວິນາທີ)
            try:
                count_query = f"SELECT count() FROM {database}.{table_name} LIMIT 1 SETTINGS max_execution_time=2"
                count_result = self.client.query(count_query)
                total_rows = count_result.result_rows[0][0] if count_result.result_rows else 0
            except:
                total_rows = 0  # ຖ້າ timeout ຫຼືມີບັນຫາ
            
            return TableInfo(
                database=database,
                table_name=table_name,
                columns=columns,
                total_rows=total_rows
            )
            
        except Exception as e:
            print(f"    ✗ ເກີດຂໍ້ຜິດພາດກັບ {table_name}: {e}")
            return None
    
    def export_schema_to_json(self, output_path: str = "database_schema.json"):
        """ສົ່ງອອກ Schema ເປັນ JSON file"""
        if not self.schema_cache:
            self.discover_all_schemas()
        
        data = {
            'last_updated': self.schema_cache.last_updated.isoformat(),
            'total_tables': len(self.schema_cache.tables),
            'tables': {key: table.to_dict() for key, table in self.schema_cache.tables.items()}
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"✓ ສົ່ງອອກ Schema ໄປຍັງ {output_path}")
        return output_path

# ════════════════════════════════════════════════════════════════════
# 🤖 INTELLIGENT TABLE SELECTOR
# ════════════════════════════════════════════════════════════════════

class IntelligentTableSelector:
    """
    ລະບົບຄັດເລືອກຕາຕະລາງອັດສະລິຍະ - ວິເຄາະຄຳຖາມລູກຄ້າ ແລະ ຊອກຫາຕາຕະລາງທີ່ກ່ຽວຂ້ອງ
    """
    
    # ຄຳສຳຄັນທີ່ແມັບກັບແຕ່ລະໝວດໝູ່ (ປັບປຸງແລ້ວ - ເພີ່ມຄຳສຳຄັນ + descriptions)
    KEYWORD_MAPPINGS = {
        # ກ່ຽວກັບ Package/ສິນຄ້າ
        'package': {
            'keywords': ['package', 'ແພັກເກັດ', 'ເແພັກເກັດ', 'ສິນຄ້າ', 'ລາຄາ', 'ກີບ', 'price', 'product', 'offer', 
                        'ໂປຣໂມຊັ່ນ', 'ສຸດຄຸ້ມ', 'ຖືກ', 'ແພງ', 'ເລືອກ', 'ແນະນຳ', 'ມີຫຍັງ', 'ດີທີ່ສຸດ'],
            'tables': ['super_novar_data'],
            'description': 'Package/ສິນຄ້າທີ່ມີລາຍລະອຽດກ່ຽວກັບລາຄາ, data, ອາຍຸໃຊ້ງານ'
        },
        
        # ກ່ຽວກັບເບີໂທ/ລູກຄ້າ
        'phone': {
            'keywords': ['ເບີ', 'ໂທລະສັບ', 'msisdn', 'phone', 'ລູກຄ້າ', 'customer', 'subscriber', 
                        '205', '203', '209', 'ເບີໂທ', 'ເບີໃຊ້', 'ຊື່', 'ທີ່ຢູ່'],
            'tables': ['super_novar_data', 'callcenter_data', 'cbs_refill'],
            'description': 'ຂໍ້ມູນລູກຄ້າ, ເບີໂທ, ປະຫວັດການໃຊ້ງານ'
        },
        
        # ກ່ຽວກັບ Call Center/ບັນຫາ/ປະຫວັດ
        'callcenter': {
            'keywords': ['call center', 'ບັນຫາ', 'ຮ້ອງທຸກ', 'complaint', 'ຕິດຕໍ່', 'ໂທເຂົ້າ', 'ປະຫວັດ', 
                        'classification', 'ເຄີຍ', 'ມີບໍ່', 'ກວດສອບ', 'ກວດ', 'ເຊັກ', 'ເຄີຍໂທ', 'ເຄີຍຮ້ອງທຸກ'],
            'tables': ['callcenter_data'],
            'description': 'ປະຫວັດການຕິດຕໍ່ Call Center, ປະເພດບັນຫາ, ການແກ້ໄຂ'
        },
        
        # ກ່ຽວກັບການເຕີມເງິນ
        'refill': {
            'keywords': ['ເຕີມ', 'ເຕີມເງິນ', 'refill', 'topup', 'ຊຳລະ', 'payment', 'ຊ່ອງທາງ', 'channel',
                        'ຈ່າຍ', 'ຄ່າໃຊ້ຈ່າຍ', 'ເງິນ', 'ປະຫວັດເຕີມ', 'ການເຕີມ'],
            'tables': ['cbs_refill'],
            'description': 'ປະຫວັດການເຕີມເງິນ, ຊ່ອງທາງການເຕີມ, ຈຳນວນເງິນ'
        },
        
        # ກ່ຽວກັບເນັດ/ຄວາມໄວ/Cell
        'network': {
            'keywords': ['ເນັດ', 'internet', 'data', 'ຊ້າ', 'slow', 'speed', 'ຄວາມໄວ', 'cell', 'ສັນຍານ', 
                        'signal', 'coverage', 'ໄວ', 'ຕັດ', 'ຂາດ', 'ບໍ່ມີ', 'ອ່ອນ', '4G', '5G', 'LTE'],
            'tables': ['Epc_data_usage', 'super_novar_data'],
            'description': 'ຂໍ້ມູນການໃຊ້ງານເນັດ, Cell site, ຄວາມໄວ, ປະລິມານຂໍ້ມູນ'
        },
        
        # ກ່ຽວກັບການໃຊ້ງານ/ສະຖິຕິ
        'usage': {
            'keywords': ['ໃຊ້', 'usage', 'ການໃຊ້ງານ', 'consumption', 'Vol_MB', 'volume', 'ຂໍ້ມູນ', 'session',
                        'ສະຖິຕິ', 'ຈຳນວນ', 'ເທົ່າໃດ', 'ເຮັດຫຍັງ', 'ກິດຈະກຳ'],
            'tables': ['Epc_data_usage', 'most_used_product_per_customer'],
            'description': 'ສະຖິຕິການໃຊ້ງານ, Package ທີ່ໃຊ້ເລື້ອຍ, ປະລິມານ data'
        },
        
        # ກ່ຽວກັບທີ່ຢູ່/ພື້ນທີ່
        'location': {
            'keywords': ['ທີ່ຢູ່', 'ບ້ານ', 'ເມືອງ', 'ແຂວງ', 'province', 'district', 'village', 'location', 
                        'area', 'ພາກ', 'ເຂດ', 'ສະຖານທີ່', 'ບ່ອນ', 'ຢູ່ໃສ'],
            'tables': ['super_novar_data'],
            'description': 'ທີ່ຢູ່ລົງທະບຽນ, ເຂດພື້ນທີ່ບິຣການ'
        },
        
        # ກ່ຽວກັບສົມດຸນ/ເຄຣດິດ
        'balance': {
            'keywords': ['ສົມດຸນ', 'balance', 'ເຄຣດິດ', 'credit', 'ເງິນເຫຼືອ', 'ເຊັກເງິນ', 'ກວດສົມດຸນ',
                        'ໃຊ້ໄດ້', 'ຍັງເຫຼືອ'],
            'tables': ['super_novar_data', 'cbs_refill'],
            'description': 'ສົມດຸນເງິນ, ສະຖານະບັນຊີ'
        },
        
        # ກ່ຽວກັບຜະລິດຕະພັນ/ບິຣການ
        'product': {
            'keywords': ['ຜະລິດຕະພັນ', 'product', 'ບິຣການ', 'service', 'feature', 'ຄຸນສົມບັດ', 
                        'ສິ່ງທີ່ໄດ້', 'ມີອັນໃດ', 'ແນະນຳ'],
            'tables': ['super_novar_data', 'most_used_product_per_customer'],
            'description': 'ຜະລິດຕະພັນ/ບິຣການຕ່າງໆ, Package ນິຍົມ'
        }
    }
    
    def __init__(self, schema_knowledge: SchemaKnowledge):
        self.schema = schema_knowledge
    
    def select_relevant_tables(self, customer_question: str) -> List[Tuple[TableInfo, float]]:
        """
        ວິເຄາະຄຳຖາມ ແລະ ຄັດເລືອກຕາຕະລາງທີ່ກ່ຽວຂ້ອງພ້ອມຄະແນນ
        
        Returns:
            List[Tuple[TableInfo, float]]: [(table, confidence_score), ...]
        """
        question_lower = customer_question.lower()
        table_scores = {}  # {table_name: score}
        
        # ວິເຄາະຕາມ keyword mappings
        for category, config in self.KEYWORD_MAPPINGS.items():
            keywords = config['keywords']
            tables = config['tables']
            
            # ກວດສອບວ່າມີຄຳສຳຄັນໃນຄຳຖາມບໍ່
            keyword_matches = sum(1 for kw in keywords if kw in question_lower)
            
            if keyword_matches > 0:
                # ເພີ່ມຄະແນນໃຫ້ກັບຕາຕະລາງທີ່ກ່ຽວຂ້ອງ
                for table_name in tables:
                    table = self.schema.get_table_by_name(table_name)
                    if table:
                        key = f"{table.database}.{table.table_name}"
                        table_scores[key] = table_scores.get(key, 0) + keyword_matches
        
        # ຈັດລຽງຕາມຄະແນນ
        sorted_tables = sorted(table_scores.items(), key=lambda x: x[1], reverse=True)
        
        # ສ້າງຜົນລັບພ້ອມຄະແນນຄວາມໜ້າເຊື່ອຖື
        results = []
        max_score = sorted_tables[0][1] if sorted_tables else 1
        
        for table_key, score in sorted_tables[:5]:  # ເອົາ 5 ຕາຕະລາງແຮກ
            table = self.schema.tables[table_key]
            confidence = min(score / max_score, 1.0)  # ປັບເປັນ 0-1
            results.append((table, confidence))
        
        return results
    
    def get_table_columns_text(self, table: TableInfo, max_columns: int = 20) -> str:
        """ສ້າງຂໍ້ຄວາມອະທິບາຍ columns ຂອງຕາຕະລາງ"""
        columns_text = f"\nຕາຕະລາງ: {table.database}.{table.table_name}\n"
        columns_text += f"ຈຳນວນ rows: {table.total_rows:,}\n"
        columns_text += "Columns:\n"
        
        for i, col in enumerate(table.columns[:max_columns], 1):
            comment = f" -- {col.comment}" if col.comment else ""
            columns_text += f"  {i}. {col.name} ({col.data_type}){comment}\n"
        
        if len(table.columns) > max_columns:
            columns_text += f"  ... (ອີກ {len(table.columns) - max_columns} columns)\n"
        
        return columns_text

# ════════════════════════════════════════════════════════════════════
# 🎯 RAG ORCHESTRATOR - ຫົວໃຈຂອງລະບົບ
# ════════════════════════════════════════════════════════════════════

class RAGOrchestrator:
    """
    ຕົວປະສານງານລະບົບ RAG ທັງໝົດ - ເຊື່ອມຕໍ່ທຸກສ່ວນເຂົ້າດ້ວຍກັນ
    """
    
    def __init__(self):
        self.discovery_engine = SchemaDiscoveryEngine()
        self.schema_knowledge: Optional[SchemaKnowledge] = None
        self.table_selector: Optional[IntelligentTableSelector] = None
        self.initialized = False
    
    def initialize(self, force_refresh: bool = False):
        """ເປີດໃຊ້ງານລະບົບ RAG"""
        print("\n🚀 ກຳລັງເປີດໃຊ້ລະບົບ RAG...")
        
        # ດຶງ Schema ທັງໝົດ
        self.schema_knowledge = self.discovery_engine.discover_all_schemas(force_refresh)
        
        # ສ້າງ Table Selector
        self.table_selector = IntelligentTableSelector(self.schema_knowledge)
        
        self.initialized = True
        print("✅ ລະບົບ RAG ພ້ອມໃຊ້ງານ!\n")
    
    def process_question(self, customer_question: str) -> Dict[str, Any]:
        """
        ປະມວນຜົນຄຳຖາມລູກຄ້າດ້ວຍລະບົບ RAG
        
        Returns:
            {
                'relevant_tables': List[TableInfo],
                'context': str,  # ຂໍ້ມູນ schema ສຳລັບ AI
                'confidence': float
            }
        """
        if not self.initialized:
            self.initialize()
        
        # ຄັດເລືອກຕາຕະລາງທີ່ກ່ຽວຂ້ອງ
        selected_tables = self.table_selector.select_relevant_tables(customer_question)
        
        if not selected_tables:
            return {
                'relevant_tables': [],
                'context': "ບໍ່ພົບຕາຕະລາງທີ່ກ່ຽວຂ້ອງໃນ Database",
                'confidence': 0.0
            }
        
        # ສ້າງ context ສຳລັບ AI
        context_parts = []
        context_parts.append("📊 ຕາຕະລາງທີ່ກ່ຽວຂ້ອງໃນ Database:")
        
        for table, confidence in selected_tables:
            context_parts.append(f"\n{'='*60}")
            context_parts.append(self.table_selector.get_table_columns_text(table))
            context_parts.append(f"ຄະແນນຄວາມກ່ຽວຂ້ອງ: {confidence:.2%}")
        
        return {
            'relevant_tables': [table for table, _ in selected_tables],
            'context': '\n'.join(context_parts),
            'confidence': selected_tables[0][1] if selected_tables else 0.0
        }
    
    def get_table_info_for_ai(self, table_name: str, database: str = None) -> Optional[str]:
        """ດຶງຂໍ້ມູນຕາຕະລາງສຳລັບ AI"""
        if not self.initialized:
            self.initialize()
        
        table = self.schema_knowledge.get_table_by_name(table_name, database)
        if table:
            return self.table_selector.get_table_columns_text(table)
        return None

# ════════════════════════════════════════════════════════════════════
# 🧪 TESTING & DEMO
# ════════════════════════════════════════════════════════════════════

def demo_rag_system():
    """ທົດສອບລະບົບ RAG"""
    print("\n" + "="*70)
    print("🧪 ເລີ່ມທົດສອບລະບົບ RAG")
    print("="*70)
    
    # ສ້າງ RAG Orchestrator
    rag = RAGOrchestrator()
    rag.initialize()
    
    # ທົດສອບດ້ວຍຄຳຖາມຕ່າງໆ
    test_questions = [
        "ລູກຄ້າຕ້ອງການຢາກໄດ້ເເພັກເກັດສຸດຄຸ້ມໃນລາຄາ 50,000 ກີບ",
        "ເບີ 2055401214 ເນັດຊ້າ ກວດໃຫ້ດ້ວຍ",
        "ເບີນີ້ເຄີຍໂທເຂົ້າ Call Center ບໍ່?",
        "ປະຫວັດການເຕີມເງິນຂອງເບີນີ້ເປັນແນວໃດ?",
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n📝 ທົດສອບຄັ້ງທີ່ {i}: {question}")
        print("-" * 70)
        
        result = rag.process_question(question)
        
        print(f"ພົບຕາຕະລາງ: {len(result['relevant_tables'])} ຕາຕະລາງ")
        print(f"ຄະແນນຄວາມໜ້າເຊື່ອຖື: {result['confidence']:.2%}")
        
        if result['relevant_tables']:
            print("ລາຍການຕາຕະລາງ:")
            for table in result['relevant_tables']:
                print(f"  • {table.database}.{table.table_name} ({len(table.columns)} columns)")
    
    # ສົ່ງອອກ Schema
    rag.discovery_engine.export_schema_to_json()
    
    print("\n" + "="*70)
    print("✅ ສຳເລັດການທົດສອບ!")
    print("="*70)

# ════════════════════════════════════════════════════════════════════
# 🎬 MAIN EXECUTION
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ເປີດໃຊ້ງານລະບົບ RAG ແລະ ທົດສອບ
    demo_rag_system()
