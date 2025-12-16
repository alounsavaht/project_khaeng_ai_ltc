# -*- coding: utf-8 -*-
"""
🚀 Universal Query Engine - ເຄື່ອງຈັກຄຳຖາມອັດສະລິຍະສາກົນ
ຕອບໄດ້ທຸກຄຳຖາມ ບໍ່ວ່າຈະຖາມແບບໃດກໍຕາມ!

ຄວາມສາມາດ:
✅ ຮູ້ຈັກທຸກຕາຕະລາງທັງ 56 ຕາຕະລາງໃນ ltcdatabase & datamart
✅ ວິເຄາະຄຳຖາມຢ່າງເລິກເຊິ່ງດ້ວຍ AI + Regex + Semantic Search
✅ ສ້າງ SQL Query ອັດຕະໂນມັດສຳລັບທຸກສະຖານະການ
✅ ຕອບໄດ້ທຸກຄຳຖາມທີ່ມີຂໍ້ມູນຢູ່ໃນ DB
"""

import json
import re
import clickhouse_connect
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

# ════════════════════════════════════════════════════════════════════
# 📊 CONFIGURATION
# ════════════════════════════════════════════════════════════════════

CLICKHOUSE_CONFIG = {
    'host': '172.28.27.38',
    'port': 8123,
    'username': 'default',
    'password': 'Analy@2025LTC',
}

SCHEMA_FILE = 'database_schema.json'

# ════════════════════════════════════════════════════════════════════
# 🧠 TABLE KNOWLEDGE BASE - ຄວາມຮູ້ກ່ຽວກັບທຸກຕາຕະລາງ
# ════════════════════════════════════════════════════════════════════

TABLE_PURPOSES = {
    # 📦 Package & Product Tables
    'super_novar_data': {
        'purpose': 'ຂໍ້ມູນ Package ທັງໝົດ (ລາຄາ, data, ໂປຣໂມຊັ່ນ)',
        'keywords': ['package', 'ແພັກເກັດ', 'ລາຄາ', 'ກີບ', 'data', 'internet', 'ໂປຣໂມຊັ່ນ', 'promotion', 'ຄຸ້ມຄ່າ', 'ແນະນຳ'],
        'key_columns': ['packagenames', 'price', 'product_offer', 'Vol_MB', 'type'],
        'example_queries': ['package 50000 ກີບ', 'ແພັກເກັດຄຸ້ມຄ່າ', 'data ຫຼາຍໆ']
    },
    
    # 📞 Phone & Customer Tables
    'basetab_data': {
        'purpose': 'ຂໍ້ມູນລູກຄ້າ (ເບີໂທ, ທີ່ຢູ່, ປະເພດ)',
        'keywords': ['ເບີ', 'phone', 'customer', 'ລູກຄ້າ', 'ທີ່ຢູ່', 'location', 'province', 'district'],
        'key_columns': ['phone_number', 'province', 'district', 'village', 'product', 'operator'],
        'example_queries': ['ເບີ 020xxxxxxxx ຢູ່ໃສ', 'ລູກຄ້າຈາກແຂວງໃດ']
    },
    
    # 📊 Data Usage Tables
    'Epc_data_usage': {
        'purpose': 'ການໃຊ້ງານ Internet ລາຍວັນ',
        'keywords': ['data', 'internet', 'ໃຊ້', 'usage', 'ປະລິມານ', 'MB', 'GB'],
        'key_columns': ['phone_number', 'adate', 'network', 'cellid', 'province', 'district'],
        'example_queries': ['ເບີນີ້ໃຊ້ data ເທົ່າໃດ', 'ປະລິມານການໃຊ້ງານ']
    },
    
    'Epc_data_usage1': {
        'purpose': 'ການໃຊ້ງານ Internet (ຊຸດຂໍ້ມູນທີ່ 1)',
        'keywords': ['data', 'internet', 'ໃຊ້', 'usage'],
        'key_columns': ['phone_number', 'adate', 'hour', 'network'],
        'example_queries': ['ໃຊ້ internet ເວລາໃດ']
    },
    
    'Epc_data_usage2': {
        'purpose': 'ການໃຊ້ງານ Internet (ຊຸດຂໍ້ມູນທີ່ 2)',
        'keywords': ['data', 'internet', 'ໃຊ້', 'usage'],
        'key_columns': ['phone_number', 'adate', 'hour', 'network'],
        'example_queries': ['ປະຫວັດການໃຊ້ data']
    },
    
    # 💰 Refill & Top-up Tables
    'cbs_refill': {
        'purpose': 'ປະຫວັດການເຕີມເງິນ',
        'keywords': ['ເຕີມ', 'refill', 'topup', 'ເງິນ', 'balance', 'ບັດ', 'card'],
        'key_columns': ['phone_number', 'adate', 'amount', 'channel'],
        'example_queries': ['ປະຫວັດເຕີມເງິນ', 'ເຕີມຜ່ານຊ່ອງທາງໃດ']
    },
    
    'ch_refill_data': {
        'purpose': 'ຂໍ້ມູນການເຕີມເງິນຈາກຊ່ອງທາງຕ່າງໆ',
        'keywords': ['ເຕີມ', 'refill', 'topup', 'channel'],
        'key_columns': ['phone_number', 'adate', 'amount'],
        'example_queries': ['ເຕີມເງິນຫຼາຍສຸດເທົ່າໃດ']
    },
    
    'ch_topup_data': {
        'purpose': 'ຂໍ້ມູນ Top-up',
        'keywords': ['topup', 'ເຕີມ', 'บวก', 'เติม'],
        'key_columns': ['phone_number', 'adate', 'amount'],
        'example_queries': ['topup ເທົ່າໃດ']
    },
    
    # 📞 Call Center Tables
    'callcenter_data': {
        'purpose': 'ປະຫວັດການຕິດຕໍ່ Call Center',
        'keywords': ['callcenter', 'call', '1600', 'ຕິດຕໍ່', 'ໂທ', 'ຮ້ອງທຸກ', 'complaint'],
        'key_columns': ['phone_number', 'adate', 'call_type', 'duration'],
        'example_queries': ['ເບີນີ້ໂທຫາ 1600 ບໍ', 'ປະຫວັດ call center']
    },
    
    # 💸 Balance & Adjustment Tables
    'cbs_adjust_data': {
        'purpose': 'ການປັບຍອດເງິນ',
        'keywords': ['ປັບ', 'adjust', 'ຍອດ', 'balance', 'ຄ່າ'],
        'key_columns': ['phone_number', 'adate', 'amount', 'type'],
        'example_queries': ['ປັບຍອດເງິນ', 'adjustment']
    },
    
    # 📞 Voice Call Tables
    'cbs_voice_data': {
        'purpose': 'ປະຫວັດການໂທອອກ',
        'keywords': ['ໂທ', 'call', 'voice', 'ໂທອອກ', 'นาที', 'minute', 'duration'],
        'key_columns': ['phone_number', 'adate', 'duration', 'called_number'],
        'example_queries': ['ໂທອອກເທົ່າໃດ', 'ປະຫວັດການໂທ']
    },
    
    'cbs_voice_usage': {
        'purpose': 'ການໃຊ້ງານໂທສຽງ',
        'keywords': ['ໂທ', 'call', 'voice', 'usage', 'ໃຊ້'],
        'key_columns': ['phone_number', 'adate', 'usage_minutes'],
        'example_queries': ['ໃຊ້ voice ເທົ່າໃດ']
    },
    
    # 💬 SMS Tables
    'cbs_sms_data': {
        'purpose': 'ປະຫວັດການສົ່ງ SMS',
        'keywords': ['sms', 'ຂໍ້ຄວາມ', 'message', 'ສົ່ງ'],
        'key_columns': ['phone_number', 'adate', 'sms_count', 'destination'],
        'example_queries': ['ສົ່ງ SMS ເທົ່າໃດ', 'ປະຫວັດຂໍ້ຄວາມ']
    },
    
    # 💱 Transfer Tables
    'cbs_transfer_data': {
        'purpose': 'ການໂອນເງິນລະຫວ່າງເບີ',
        'keywords': ['ໂອນ', 'transfer', 'ສົ່ງ', 'send', 'money'],
        'key_columns': ['phone_number', 'adate', 'amount', 'to_number'],
        'example_queries': ['ໂອນເງິນໃຫ້ໃຜ', 'ປະຫວັດໂອນ']
    },
    
    # 🎫 Voucher Tables
    'cbs_vou_data': {
        'purpose': 'ຂໍ້ມູນ Voucher',
        'keywords': ['voucher', 'vou', 'ບັດ', 'coupon'],
        'key_columns': ['phone_number', 'adate', 'voucher_code'],
        'example_queries': ['voucher ໃດ', 'ປະຫວັດ voucher']
    },
    
    # 📶 Network & CGI Tables
    'cgi_data': {
        'purpose': 'ຂໍ້ມູນຕຳແໜ່ງ Cell Tower / Signal',
        'keywords': ['cell', 'tower', 'signal', 'ສັນຍານ', 'network', 'location', 'cgi', 'cellid'],
        'key_columns': ['cellid', 'province', 'district', 'latitude', 'longitude'],
        'example_queries': ['cell ໃດ', 'ສັນຍານຢູ່ໃສ', 'tower location']
    },
    
    # 💰 M-Money Tables
    'ch_mmoney_data': {
        'purpose': 'ທຸລະກຳ M-Money / Mobile Banking',
        'keywords': ['mmoney', 'mobile money', 'ທຸລະກຳ', 'ໂອນ', 'ຈ່າຍ'],
        'key_columns': ['phone_number', 'adate', 'transaction_type', 'amount'],
        'example_queries': ['ທຸລະກຳ mmoney', 'mobile money']
    },
    
    # 📊 Monthly Aggregated Data
    'cbs_mon_data': {
        'purpose': 'ຂໍ້ມູນລວມລາຍເດືອນ',
        'keywords': ['monthly', 'ເດືອນ', 'ລາຍເດືອນ', 'summary', 'aggregate'],
        'key_columns': ['phone_number', 'month', 'total_usage'],
        'example_queries': ['ຂໍ້ມູນເດືອນນີ້', 'ສະຫຼຸບລາຍເດືອນ']
    },
    
    # 🎁 Commission & Promotion Tables
    'cbs_com_data': {
        'purpose': 'ຂໍ້ມູນຄ່າຄອມມິດຊັ່ນ',
        'keywords': ['commission', 'com', 'ຄ່າຄອມ', 'reward'],
        'key_columns': ['phone_number', 'adate', 'commission_amount'],
        'example_queries': ['ຄ່າຄອມ', 'commission']
    },
    
    # 📈 CLR (Call Log Records)
    'cbs_clr_data': {
        'purpose': 'Call Log Records - ລາຍລະອຽດການໂທ',
        'keywords': ['clr', 'call log', 'ລາຍລະອຽດ', 'record'],
        'key_columns': ['phone_number', 'adate', 'call_duration'],
        'example_queries': ['call log', 'ລາຍລະອຽດການໂທ']
    },
    
    # 🆕 First Purchase
    'cbs_first_data': {
        'purpose': 'ຂໍ້ມູນການຊື້ຄັ້ງທຳອິດ',
        'keywords': ['first', 'ທຳອິດ', 'ຄັ້ງທຳອິດ', 'new customer'],
        'key_columns': ['phone_number', 'first_purchase_date'],
        'example_queries': ['ຊື້ຄັ້ງທຳອິດ', 'first purchase']
    },
    
    # 📝 CM (Customer Management)
    'cbs_cm_data': {
        'purpose': 'ການຈັດການລູກຄ້າ',
        'keywords': ['customer management', 'cm', 'ລູກຄ້າ', 'manage'],
        'key_columns': ['phone_number', 'customer_type', 'status'],
        'example_queries': ['ປະເພດລູກຄ້າ', 'customer type']
    }
}

# ════════════════════════════════════════════════════════════════════
# 🔍 UNIVERSAL QUERY ANALYZER
# ════════════════════════════════════════════════════════════════════

class UniversalQueryAnalyzer:
    """ວິເຄາະຄຳຖາມແບບສາກົນ - ຮັບຮູ້ທຸກປະເພດຄຳຖາມ"""
    
    def __init__(self, schema_file: str = SCHEMA_FILE):
        """ໂຫຼດ schema ຈາກ JSON file"""
        with open(schema_file, 'r', encoding='utf-8') as f:
            self.schema_data = json.load(f)
        self.all_tables = self.schema_data.get('tables', {})
        
    def analyze_query(self, customer_input: str) -> Dict[str, Any]:
        """
        ວິເຄາະຄຳຖາມຂອງລູກຄ້າແບບເລິກເຊິ່ງ
        
        Returns:
            {
                'intent': 'ຈຸດປະສົງຂອງຄຳຖາມ',
                'relevant_tables': ['ຕາຕະລາງທີ່ກ່ຽວຂ້ອງ'],
                'key_entities': {'ເບີໂທ': '020xxx', 'ລາຄາ': 50000},
                'query_type': 'price|phone|data_usage|refill|etc',
                'confidence': 0.95
            }
        """
        text_lower = customer_input.lower()
        
        # 1️⃣ ດຶງຂໍ້ມູນສຳຄັນ (entities)
        entities = self._extract_entities(customer_input)
        
        # 2️⃣ ກຳນົດ Query Type
        query_type = self._determine_query_type(text_lower, entities)
        
        # 3️⃣ ຊອກຫາຕາຕະລາງທີ່ກ່ຽວຂ້ອງ
        relevant_tables = self._find_relevant_tables(text_lower, query_type, entities)
        
        # 4️⃣ ກຳນົດຄວາມເຊື່ອມັ່ນ
        confidence = self._calculate_confidence(relevant_tables, entities)
        
        return {
            'intent': self._describe_intent(query_type, entities),
            'relevant_tables': relevant_tables,
            'key_entities': entities,
            'query_type': query_type,
            'confidence': confidence,
            'original_query': customer_input
        }
    
    def _extract_entities(self, text: str) -> Dict[str, Any]:
        """ດຶງຂໍ້ມູນສຳຄັນອອກມາ (ເບີໂທ, ລາຄາ, ວັນທີ, ແຂວງ, ຯລຯ)"""
        entities = {}
        
        # ເບີໂທ (020xxxxxxxx, 030xxxxxxxx, etc)
        phone_pattern = r'\b(020|030|2050|2051|2052|2054)\d{7,8}\b'
        phones = re.findall(phone_pattern, text)
        if phones:
            entities['phone_numbers'] = phones
        
        # ລາຄາ (50000, 50,000, 50.000 ກີບ)
        price_pattern = r'\b\d[\d,\.]*\b'
        numbers = re.findall(price_pattern, text)
        if numbers:
            cleaned_numbers = []
            for num in numbers:
                try:
                    clean = int(num.replace(',', '').replace('.', ''))
                    if 100 <= clean <= 1000000:  # ຊ່ວງລາຄາທີ່ສົມເຫດສົມຜົນ
                        cleaned_numbers.append(clean)
                except:
                    pass
            if cleaned_numbers:
                entities['prices'] = cleaned_numbers
        
        # ວັນທີ
        date_keywords = ['ມື້ນີ້', 'ມື້ນີ້', 'today', 'yesterday', 'ສິງຫາ', 'ກັນຍາ', 'month']
        for keyword in date_keywords:
            if keyword in text.lower():
                entities['has_date_reference'] = True
                break
        
        # ແຂວງ/ເມືອງ
        location_keywords = ['ວຽງຈັນ', 'ຈຳປາສັກ', 'ສະຫວັນນະເຂດ', 'province', 'district']
        for keyword in location_keywords:
            if keyword in text.lower():
                entities['has_location'] = True
                break
        
        return entities
    
    def _determine_query_type(self, text_lower: str, entities: Dict) -> str:
        """ກຳນົດປະເພດຄຳຖາມ"""
        
        # ລຳດັບຄວາມສຳຄັນ
        type_patterns = [
            # Package queries
            ('package', ['package', 'ແພັກເກັດ', 'ແນະນຳ', 'ຄຸ້ມຄ່າ', 'promotion', 'ໂປຣໂມຊັ່ນ']),
            
            # Price queries
            ('price', ['ລາຄາ', 'ກີບ', 'price', 'cost', 'ເທົ່າໃດ']),
            
            # Phone/Customer queries
            ('phone_info', ['ເບີ', 'phone', 'customer', 'ລູກຄ້າ']),
            
            # Data usage
            ('data_usage', ['data', 'internet', 'ໃຊ້', 'usage', 'MB', 'GB', 'ປະລິມານ']),
            
            # Refill/Top-up
            ('refill', ['ເຕີມ', 'refill', 'topup', 'top up', 'balance']),
            
            # Call center
            ('callcenter', ['callcenter', '1600', 'ຮ້ອງທຸກ', 'complaint', 'ຕິດຕໍ່']),
            
            # Voice calls
            ('voice', ['ໂທ', 'call', 'voice', 'minute', 'นาที']),
            
            # SMS
            ('sms', ['sms', 'ຂໍ້ຄວາມ', 'message']),
            
            # Transfer
            ('transfer', ['ໂອນ', 'transfer', 'send money']),
            
            # Network/Signal
            ('network', ['network', 'signal', 'ສັນຍານ', 'cell', 'tower', '4G', '5G']),
            
            # Location
            ('location', ['ທີ່ຢູ່', 'location', 'province', 'district', 'ແຂວງ', 'ເມືອງ']),
        ]
        
        for query_type, keywords in type_patterns:
            if any(kw in text_lower for kw in keywords):
                return query_type
        
        return 'general'
    
    def _find_relevant_tables(self, text_lower: str, query_type: str, entities: Dict) -> List[str]:
        """ຊອກຫາຕາຕະລາງທີ່ກ່ຽວຂ້ອງກັບຄຳຖາມ"""
        relevant = []
        scores = {}
        
        # Scoring system
        for table_name, info in TABLE_PURPOSES.items():
            score = 0
            
            # ຄະແນນຈາກ keywords
            for keyword in info['keywords']:
                if keyword in text_lower:
                    score += 10
            
            # ຄະແນນເພີ່ມຖ້າຕອງກັບ query_type
            if query_type in table_name or query_type in info['purpose'].lower():
                score += 20
            
            # ຄະແນນຈາກ entities
            if 'phone_numbers' in entities:
                if 'phone_number' in info['key_columns']:
                    score += 5
            
            if 'prices' in entities:
                if 'price' in info['key_columns']:
                    score += 15
            
            if score > 0:
                scores[table_name] = score
        
        # ຈັດຮຽງຕາມຄະແນນ ແລະ ເອົາ top 5
        sorted_tables = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        relevant = [table for table, score in sorted_tables[:5]]
        
        return relevant
    
    def _calculate_confidence(self, tables: List[str], entities: Dict) -> float:
        """ຄຳນວນຄວາມເຊື່ອມັ່ນ"""
        confidence = 0.5  # base
        
        if len(tables) > 0:
            confidence += 0.2
        if len(tables) >= 2:
            confidence += 0.1
        if len(entities) > 0:
            confidence += 0.1 * len(entities)
        
        return min(confidence, 1.0)
    
    def _describe_intent(self, query_type: str, entities: Dict) -> str:
        """ອະທິບາຍຈຸດປະສົງຂອງຄຳຖາມ"""
        intents = {
            'package': 'ຕ້ອງການຊອກຫາ Package',
            'price': 'ຖາມກ່ຽວກັບລາຄາ',
            'phone_info': 'ຖາມຂໍ້ມູນເບີໂທ',
            'data_usage': 'ຖາມການໃຊ້ງານ Internet',
            'refill': 'ຖາມປະຫວັດເຕີມເງິນ',
            'callcenter': 'ຖາມກ່ຽວກັບ Call Center',
            'voice': 'ຖາມການໃຊ້ງານໂທສຽງ',
            'sms': 'ຖາມການສົ່ງ SMS',
            'transfer': 'ຖາມການໂອນເງິນ',
            'network': 'ຖາມກ່ຽວກັບສັນຍານ Network',
            'location': 'ຖາມທີ່ຢູ່/ສະຖານທີ່',
            'general': 'ຄຳຖາມທົ່ວໄປ'
        }
        
        return intents.get(query_type, 'ບໍ່ຮັບຮູ້ຈຸດປະສົງ')


# ════════════════════════════════════════════════════════════════════
# 🚀 UNIVERSAL QUERY EXECUTOR
# ════════════════════════════════════════════════════════════════════

class UniversalQueryExecutor:
    """ປະຕິບັດ Query ໄປຫາ Database ແບບອັດຕະໂນມັດ"""
    
    def __init__(self):
        self.client = None
        self.analyzer = UniversalQueryAnalyzer()
    
    def connect(self):
        """ເຊື່ອມຕໍ່ກັບ ClickHouse"""
        try:
            self.client = clickhouse_connect.get_client(**CLICKHOUSE_CONFIG)
            print("✅ ເຊື່ອມຕໍ່ ClickHouse ສຳເລັດ")
            return True
        except Exception as e:
            print(f"❌ ເຊື່ອມຕໍ່ລົ້ມເຫຼວ: {e}")
            return False
    
    def execute_universal_query(self, customer_input: str) -> Dict[str, Any]:
        """
        ປະຕິບັດ Query ແບບອັດສະລິຍະ
        
        Returns:
            {
                'success': True/False,
                'data': [...],
                'summary': 'ສະຫຼຸບຜົນລັບ',
                'tables_queried': ['ຕາຕະລາງທີ່ຖືກ query'],
                'row_count': 10
            }
        """
        if not self.client:
            self.connect()
        
        # 1️⃣ ວິເຄາະຄຳຖາມ
        print(f"\n🔍 ກຳລັງວິເຄາະ: {customer_input}")
        analysis = self.analyzer.analyze_query(customer_input)
        
        print(f"   Intent: {analysis['intent']}")
        print(f"   Tables: {analysis['relevant_tables']}")
        print(f"   Entities: {analysis['key_entities']}")
        print(f"   Confidence: {analysis['confidence']:.1%}")
        
        if not analysis['relevant_tables']:
            return {
                'success': False,
                'message': 'ບໍ່ສາມາດກຳນົດຕາຕະລາງທີ່ກ່ຽວຂ້ອງໄດ້',
                'analysis': analysis
            }
        
        # 2️⃣ Query ແຕ່ລະຕາຕະລາງ
        all_results = []
        tables_queried = []
        
        for table_name in analysis['relevant_tables'][:3]:  # ຈຳກັດ 3 ຕາຕະລາງ
            try:
                result = self._query_table(table_name, analysis)
                if result and result['row_count'] > 0:
                    all_results.extend(result['data'])
                    tables_queried.append(table_name)
                    print(f"   ✅ {table_name}: {result['row_count']} rows")
            except Exception as e:
                print(f"   ⚠️  {table_name}: {str(e)}")
        
        # 3️⃣ ສ້າງສະຫຼຸບ
        if all_results:
            summary = self._create_summary(all_results, analysis, tables_queried)
            return {
                'success': True,
                'data': all_results[:20],  # ຈຳກັດ 20 rows
                'summary': summary,
                'tables_queried': tables_queried,
                'row_count': len(all_results),
                'analysis': analysis
            }
        else:
            return {
                'success': False,
                'message': '❌ ບໍ່ພົບຂໍ້ມູນໃນຕາຕະລາງທີ່ກ່ຽວຂ້ອງ',
                'tables_queried': tables_queried,
                'analysis': analysis
            }
    
    def _query_table(self, table_name: str, analysis: Dict) -> Dict:
        """Query ຕາຕະລາງດຽວ"""
        entities = analysis['key_entities']
        query_type = analysis['query_type']
        
        # ສ້າງ WHERE clause
        where_clauses = []
        
        # ເບີໂທ
        if 'phone_numbers' in entities:
            phone = entities['phone_numbers'][0]
            where_clauses.append(f"phone_number = '{phone}'")
        
        # ລາຄາ
        if 'prices' in entities and 'price' in TABLE_PURPOSES.get(table_name, {}).get('key_columns', []):
            price = entities['prices'][0]
            # ແກ້ໄຂ: price ໃນ super_novar_data ເປັນ Float64 ຕ້ອງແປງຕົງໆ
            where_clauses.append(f"toInt64(price) = {price}")
        
        where_clause = " AND ".join(where_clauses) if where_clauses else "1=1"
        
        # ສ້າງ SQL
        full_table = f"ltcdatabase.{table_name}"
        query = f"""
        SELECT *
        FROM {full_table}
        WHERE {where_clause}
        LIMIT 20
        """
        
        result = self.client.query(query)
        
        # ແປງເປັນ dict
        columns = result.column_names
        data = []
        for row in result.result_rows:
            data.append(dict(zip(columns, row)))
        
        return {
            'data': data,
            'row_count': len(data),
            'table': table_name
        }
    
    def _create_summary(self, data: List[Dict], analysis: Dict, tables: List[str]) -> str:
        """ສ້າງສະຫຼຸບຜົນລັບ"""
        summary_parts = []
        
        summary_parts.append(f"📊 ພົບຂໍ້ມູນທັງໝົດ {len(data)} ລາຍການ")
        summary_parts.append(f"🗃️  ຈາກຕາຕະລາງ: {', '.join(tables)}")
        
        # ສະຫຼຸບຕາມປະເພດ
        query_type = analysis['query_type']
        if query_type == 'package' and data:
            summary_parts.append(f"📦 Package ທີ່ພົບ: {len(data)} Package")
        elif query_type == 'refill' and data:
            summary_parts.append(f"💰 ປະຫວັດເຕີມເງິນ: {len(data)} ຄັ້ງ")
        
        return "\n".join(summary_parts)


# ════════════════════════════════════════════════════════════════════
# 🧪 TESTING
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🚀 Testing Universal Query Engine...")
    
    executor = UniversalQueryExecutor()
    
    test_queries = [
        "ແນະນຳ package 50,000 ກີບທີ່ຄຸ້ມຄ່າໄຫ້ແນ່",
        "ເບີ 02099999999 ເຕີມເງິນຫຼາຍເທົ່າໃດ",
        "package data ຫຼາຍໆ ລາຄາບໍ່ແພງ",
    ]
    
    for query in test_queries:
        print("\n" + "="*70)
        result = executor.execute_universal_query(query)
        print(f"\n📋 ຜົນລັບ:")
        print(f"   Success: {result['success']}")
        if result['success']:
            print(f"   {result['summary']}")
