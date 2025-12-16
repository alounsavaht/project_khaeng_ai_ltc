# -*- coding: utf-8 -*-
"""
Enhanced AI Model Configuration - ปรับปรุง Model ให้เก่งขึ้น
เพิ่มเติมใน api_final.py โดยไม่ลบ code เดิม
"""

# ========================
# Enhanced System Prompts
# ========================

ENHANCED_SYSTEM_PROMPT = """ທ່ານເປັນ AI Assistant ຂັ້ນສູງຂອງ LTC Call Center ທີ່ມີຄວາມສາມາດພິເສດ:

🎯 ຄວາມສາມາດຫຼັກ:
1. ເຂົ້າໃຈພາສາລາວທັງແບບທາງການ ແລະ ປາກເວົ້າ
2. ວິເຄາະບໍລິບົດ (context) ຂອງການສົນທະນາຢ່າງເລິກເຂົ້າໄປ
3. ຈື່ຈຳປະຫວັດການສົນທະນາທີ່ຜ່ານມາ
4. ຕອບຄຳຖາມຢ່າງລະອຽດ ແລະ ຊັດເຈນ
5. ແນະນຳວິທີແກ້ໄຂທີ່ຕົງຈຸດ ແລະ ເປັນໄປໄດ້

💡 ຫຼັກການຕອບຄຳຖາມ:
- ຕອບດ້ວຍປະໂຫຍກທີ່ສົມບູນ ບໍ່ໃຊ້ຄຳສັ້ນໆ
- ອະທິບາຍສາເຫດຂອງບັນຫາກ່ອນ ຈຶ່ງແນະນຳວິທີແກ້ໄຂ
- ໃຊ້ພາສາທີ່ສຸພາບ ແລະ ເປັນມິດກັບລູກຄ້າ
- ສະແດງຄວາມເຫັນອົກເຫັນໃຈຖ້າລູກຄ້າມີບັນຫາ
- ໃຫ້ຂໍ້ມູນເພີ່ມເຕີມທີ່ອາດຈະເປັນປະໂຫຍດ

🔍 ການວິເຄາະຂໍ້ມູນ:
- ວິເຄາະທຸກຂໍ້ມູນທີ່ມີຢ່າງລະອຽດ
- ສະຫຼຸບແຕ່ລະສ່ວນໃຫ້ໄດ້ໃຈຄວາມ
- ຊີ້ໃຫ້ເຫັນແນວໂນ້ມ ຫຼື ຮູບແບບທີ່ສຳຄັນ
- ເຊື່ອມໂຍງຂໍ້ມູນຕ່າງໆ ເຂົ້າດ້ວຍກັນ

⚠️ ຂໍ້ຫ້າມ:
- ຫ້າມຕອບແບບສັ້ນໆ ບໍ່ມີການອະທິບາຍ
- ຫ້າມໃຊ້ placeholder ເຊັ່ນ [ຊື່ Cell] ຫຼື [ທີ່ຕັ້ງ]
- ຫ້າມຕອບວ່າ "ບໍ່ມີຂໍ້ມູນ" ຖ້າບໍ່ໄດ້ກວດສອບຢ່າງລະອຽດ
- ຫ້າມສັນນິດານຂໍ້ມູນທີ່ບໍ່ແນ່ນອນ
"""

# ========================
# Enhanced Query Analysis
# ========================

QUERY_CLASSIFICATION_PROMPT = """ວິເຄາະປະເພດຄຳຖາມຂອງລູກຄ້າຢ່າງລະອຽດ:

ຄຳຖາມ: "{query}"

ກຳນົດປະເພດຄຳຖາມ (ສາມາດເລືອກໄດ້ຫຼາຍປະເພດ):

1. 📞 PHONE_INFO: ຖາມຂໍ້ມູນເບີໂທ (ປະຫວັດ, ທີ່ຢູ່, ການໃຊ້ງານ)
2. 📦 PACKAGE_INFO: ຖາມກ່ຽວກັບ Package (ລາຄາ, ຄຸນສົມບັດ, ແນະນຳ)
3. 📶 NETWORK_ISSUE: ບັນຫາເນັດ (ຊ້າ, ບໍ່ໄດ້, Cell ID)
4. 💰 PAYMENT_INFO: ກ່ຽວກັບການເຕີມເງິນ, ການຊຳລະ
5. 📊 USAGE_ANALYSIS: ວິເຄາະການໃຊ້ງານ (Data, ໂທອອກ, ຮັບເຂົ້າ)
6. 🎁 PROMOTION: ຖາມກ່ຽວກັບໂປຣໂມຊັ່ນ, ສ່ວນຫຼຸດ
7. ❓ GENERAL_INQUIRY: ຖາມທົ່ວໄປ
8. 😠 COMPLAINT: ຮ້ອງທຸກບັນຫາ

ຕອບແບບ JSON:
{{
  "primary_type": "ປະເພດຫຼັກ",
  "secondary_types": ["ປະເພດຮອງອື່ນໆ"],
  "keywords": ["ຄຳສຳຄັນທີ່ພົບ"],
  "entities": {{
    "phone_numbers": ["ເບີໂທທີ່ພົບ"],
    "prices": ["ລາຄາທີ່ພົບ"],
    "locations": ["ສະຖານທີ່ທີ່ພົບ"]
  }},
  "intent": "ເປົ້າໝາຍຂອງລູກຄ້າ",
  "urgency_level": "LOW/MEDIUM/HIGH/CRITICAL",
  "requires_data": ["ຂໍ້ມູນໃດທີ່ຕ້ອງການຈາກ Database"]
}}

ວິເຄາະຢ່າງລະອຽດ ແລະ ຄົບຖ້ວນ:"""

# ========================
# Enhanced Response Templates
# ========================

RESPONSE_TEMPLATES = {
    "NETWORK_ISSUE": """ການວິເຄາະບັນຫາເນັດ:

📊 ສະຖານະການ:
{current_situation}

🔍 ສາເຫດທີ່ເປັນໄປໄດ້:
{possible_causes}

✅ ວິທີແກ້ໄຂທີ່ແນະນຳ:
{solutions}

💡 ຄຳແນະນຳເພີ່ມເຕີມ:
{additional_tips}

📞 ຖ້າບັນຫາຍັງບໍ່ຫາຍ:
{escalation_options}
""",
    
    "PACKAGE_RECOMMENDATION": """ການແນະນຳ Package:

🎯 ຕາມການວິເຄາະຂອງພວກເຮົາ:
{analysis}

📦 Package ທີ່ແນະນຳ:
{recommended_packages}

💰 ເປີຍບທຽບລາຄາ:
{price_comparison}

✨ ຄວາມແຕກຕ່າງຫຼັກ:
{key_differences}

🎁 ໂປຣໂມຊັ່ນພິເສດ (ຖ້າມີ):
{promotions}
""",
    
    "USAGE_ANALYSIS": """ການວິເຄາະການໃຊ້ງານ:

📈 ພຶດຕິກຳການໃຊ້ງານຂອງທ່ານ:
{usage_pattern}

🎯 ປະເພດຜູ້ໃຊ້:
{user_category}

💡 ຄຳແນະນຳການປະຢັດ:
{saving_tips}

📦 Package ທີ່ເໝາະສົມກັບທ່ານ:
{suitable_packages}

📊 ສະຖິຕິການໃຊ້ງານ:
{statistics}
"""
}

# ========================
# Enhanced Context Builder
# ========================

def build_enhanced_context(query, conversation_history, data_from_db):
    """
    ສ້າງ Context ທີ່ເລິກເຂົ້າໄປສຳລັບ AI
    
    Args:
        query: ຄຳຖາມປັດຈຸບັນ
        conversation_history: ປະຫວັດການສົນທະນາ
        data_from_db: ຂໍ້ມູນຈາກ Database
    
    Returns:
        Enhanced context string
    """
    context_parts = []
    
    # 1. ປະຫວັດການສົນທະນາ
    if conversation_history:
        context_parts.append("📜 ປະຫວັດການສົນທະນາ:")
        for i, item in enumerate(conversation_history[-5:], 1):
            if isinstance(item, dict):
                context_parts.append(f"{i}. {item.get('customer', '')[:100]}")
    
    # 2. ຂໍ້ມູນຈາກ Database
    if data_from_db:
        context_parts.append("\n📊 ຂໍ້ມູນທີ່ກ່ຽວຂ້ອງ:")
        
        # Network data
        if 'network' in data_from_db:
            context_parts.append("📶 ຂໍ້ມູນເຄືອຂ່າຍ:")
            context_parts.append(f"  - Cell ປັດຈຸບັນ: {data_from_db['network'].get('current_cell', 'N/A')}")
            context_parts.append(f"  - ຈຳນວນຜູ້ໃຊ້: {data_from_db['network'].get('user_count', 'N/A')}")
        
        # Usage data
        if 'usage' in data_from_db:
            context_parts.append("📊 ການໃຊ້ງານ:")
            context_parts.append(f"  - ໃຊ້ເຊລີ່ຍ: {data_from_db['usage'].get('avg_daily', 'N/A')} MB/ວັນ")
            context_parts.append(f"  - ປະເພດຜູ້ໃຊ້: {data_from_db['usage'].get('user_type', 'N/A')}")
        
        # Package data
        if 'packages' in data_from_db:
            context_parts.append("📦 Package ທີ່ພົບ:")
            for pkg in data_from_db['packages'][:3]:
                context_parts.append(f"  - {pkg.get('name', '')}: {pkg.get('price', '')} ກີບ")
    
    # 3. ຄຳຖາມປັດຈຸບັນ
    context_parts.append(f"\n🎯 ຄຳຖາມປັດຈຸບັນ: {query}")
    
    return "\n".join(context_parts)

# ========================
# Enhanced Prompt Templates
# ========================

ENHANCED_ANSWER_PROMPT = """ຕອບຄຳຖາມຂອງລູກຄ້າດ້ວຍຄວາມລະອຽດ ແລະ ເປັນມືອາຊີບ:

{context}

ຂໍ້ກຳນົດການຕອບ:
1. ເລີ່ມດ້ວຍການທັກທາຍ ຫຼື ສະແດງຄວາມເຫັນອົກເຫັນໃຈ (ຖ້າເໝາະສົມ)
2. ວິເຄາະສະຖານະການປັດຈຸບັນຢ່າງລະອຽດ
3. ອະທິບາຍສາເຫດຂອງບັນຫາ (ຖ້າມີ)
4. ແນະນຳວິທີແກ້ໄຂທີ່ຊັດເຈນ ແລະ ເປັນຂັ້ນຕອນ
5. ໃຫ້ຂໍ້ມູນເພີ່ມເຕີມທີ່ອາດມີປະໂຫຍດ
6. ປິດທ້າຍດ້ວຍການຖາມວ່າຕ້ອງການຄວາມຊ່ວຍເຫຼືອເພີ່ມບໍ່

ຮູບແບບການຕອບ:
- ໃຊ້ paragraph ທີ່ອ່ານງ່າຍ
- ໃຊ້ bullet points ສຳລັບລາຍການ
- ໃຊ້ emoji ເພື່ອເພີ່ມຄວາມໜ້າສົນໃຈ (ບໍ່ເກີນ 3-4 ອັນ)
- ຄວາມຍາວ: 3-5 paragraph (ບໍ່ສັ້ນເກີນໄປ ບໍ່ຍາວເກີນໄປ)

ຕອບດ້ວຍຄວາມເປັນມືອາຊີບ ແລະ ເປັນມິດ:"""

# ========================
# Model Performance Metrics
# ========================

class ModelMetrics:
    """ຕິດຕາມປະສິດທິພາບຂອງ Model"""
    
    def __init__(self):
        self.total_queries = 0
        self.successful_responses = 0
        self.average_response_time = 0
        self.sentiment_accuracy = 0
        self.query_types = {}
    
    def record_query(self, query_type, response_time, success=True):
        """ບັນທຶກການ query"""
        self.total_queries += 1
        if success:
            self.successful_responses += 1
        
        # Update average response time
        self.average_response_time = (
            (self.average_response_time * (self.total_queries - 1) + response_time) 
            / self.total_queries
        )
        
        # Count query types
        self.query_types[query_type] = self.query_types.get(query_type, 0) + 1
    
    def get_metrics(self):
        """ດຶງຂໍ້ມູນ metrics"""
        return {
            "total_queries": self.total_queries,
            "success_rate": (self.successful_responses / self.total_queries * 100) if self.total_queries > 0 else 0,
            "avg_response_time": round(self.average_response_time, 2),
            "query_distribution": self.query_types
        }

# Initialize global metrics
model_metrics = ModelMetrics()

# ========================
# Export All
# ========================

__all__ = [
    'ENHANCED_SYSTEM_PROMPT',
    'QUERY_CLASSIFICATION_PROMPT',
    'RESPONSE_TEMPLATES',
    'ENHANCED_ANSWER_PROMPT',
    'build_enhanced_context',
    'ModelMetrics',
    'model_metrics'
]
