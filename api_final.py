# -*- coding: utf-8 -*-
import sqlite3
import time
# speech_recognition - ເຮັດໃຫ້ເປັນ optional
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False
    print("⚠️  speech_recognition ບໍ່ມີ - Microphone input ຈະບໍ່ສາມາດໃຊ້ໄດ້")

import numpy as np  # ສຳລັບ convert audio data
from datetime import datetime
from huggingface_hub import InferenceClient  # Hugging Face API
import os
import clickhouse_connect
import json  # ສຳລັບ parse JSON response
import re  # ສຳລັບ regex patterns
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

# ═══════════════════════════════════════════════════════════════════
# 🌟 RAG SYSTEM INTEGRATION - ປະສານລະບົບ RAG
# ═══════════════════════════════════════════════════════════════════
try:
    from rag_system import RAGOrchestrator
    RAG_ENABLED = True
    print("✓ RAG System ເປີດໃຊ້ງານສຳເລັດ")
except ImportError:
    RAG_ENABLED = False
    print("⚠️ RAG System ບໍ່ສາມາດໂຫຼດໄດ້ - ຈະໃຊ້ລະບົບເກົ່າແທນ")

# ສ້າງ RAG Orchestrator (Global)
rag_orchestrator = None
if RAG_ENABLED:
    try:
        rag_orchestrator = RAGOrchestrator()
        rag_orchestrator.initialize()
        print("✅ RAG Orchestrator ພ້ອມໃຊ້ງານ!")
    except Exception as e:
        print(f"⚠️ ບໍ່ສາມາດເປີດ RAG: {e}")
        RAG_ENABLED = False

# ═══════════════════════════════════════════════════════════════════
# 🚀 UNIVERSAL QUERY ENGINE - ລະບົບຄຳຖາມອັດສະລິຍະສາກົນ
# ═══════════════════════════════════════════════════════════════════
try:
    from universal_query_engine import UniversalQueryAnalyzer, UniversalQueryExecutor
    UNIVERSAL_ENGINE_ENABLED = True
    print("✓ Universal Query Engine ເປີດໃຊ້ງານສຳເລັດ")
    
    # ສ້າງ Global Universal Engine
    universal_executor = UniversalQueryExecutor()
    universal_executor.connect()
    print("✅ Universal Query Engine ພ້ອມໃຊ້ງານ - ຮູ້ຈັກທຸກຕາຕະລາງໃນ DB!")
except ImportError as e:
    UNIVERSAL_ENGINE_ENABLED = False
    universal_executor = None
    print(f"⚠️ Universal Query Engine ບໍ່ສາມາດໂຫຼດໄດ້: {e}")
except Exception as e:
    UNIVERSAL_ENGINE_ENABLED = False
    universal_executor = None
    print(f"⚠️ Universal Query Engine ເກີດຂໍ້ຜິດພາດ: {e}")

# ClickHouse Configuration
CLICKHOUSE_HOST = '172.28.27.38'
CLICKHOUSE_PORT = 8123
CLICKHOUSE_USER = 'default'
CLICKHOUSE_PASSWORD = 'Analy@2025LTC'
CLICKHOUSE_DATABASE = 'ltcdatabase'

# ═══════════════════════════════════════════════════════════════════
# 🧠 ADVANCED DEEP REASONING SYSTEM - ລະບົບຄິດເຊິງລືກຂັ້ນສູງ
# ═══════════════════════════════════════════════════════════════════

class ReasoningType(Enum):
    """ປະເພດການຄິດວິເຄາະ"""
    CHAIN_OF_THOUGHT = "chain_of_thought"  # ຄິດທີລະຂັ້ນຕອນ
    MULTI_PERSPECTIVE = "multi_perspective"  # ວິເຄາະຫຼາຍມຸມມອງ
    SELF_REFLECTION = "self_reflection"  # ຕິຊົມຕົວເອງ
    DEEP_ANALYSIS = "deep_analysis"  # ວິເຄາະເຊິງເລິກ
    CONTEXT_ENHANCEMENT = "context_enhancement"  # ເພີ່ມຄວາມເຂົ້າໃຈບິຣບົດ

@dataclass
class ThoughtStep:
    """ຂັ້ນຕອນການຄິດແຕ່ລະຂັ້ນ"""
    step_number: int
    thought: str
    reasoning: str
    confidence: float
    evidence: List[str]

@dataclass
class DeepReasoningResult:
    """ຜົນລັບການຄິດວິເຄາະເຊິງເລິກ"""
    final_answer: str
    thought_chain: List[ThoughtStep]
    confidence_score: float
    reasoning_path: str
    alternative_perspectives: List[str]
    self_critique: str
    improvement_suggestions: List[str]

class DeepReasoningEngine:
    """
    🧠 ເຄື່ອງຈັກຄິດວິເຄາະເຊິງເລິກ - Advanced Deep Reasoning Engine
    
    ລະບົບນີ້ໃຊ້ເທັກນິກການຄິດຂັ້ນສູງ:
    1. Chain of Thought (CoT) - ຄິດທີລະຂັ້ນຕອນຢ່າງລະອຽດ
    2. Multi-Step Reasoning - ວິເຄາະຫຼາຍຂັ້ນຕອນ
    3. Self-Reflection - ຕິຊົມແລະປັບປຸງຄຳຕອບ
    4. Context-Aware Analysis - ວິເຄາະຕາມບິຣບົດ
    5. Confidence Calibration - ປະເມີນຄວາມເຊື່ອໝັ້ນ
    """
    
    def __init__(self, ai_client):
        self.client = ai_client
        self.reasoning_history = []
        
    def chain_of_thought_reasoning(self, question: str, context: str = "") -> ThoughtStep:
        """
        🔗 Chain of Thought - ຄິດທີລະຂັ້ນຕອນແບບລະອຽດ
        ເຮັດໃຫ້ AI ຄິດເປັນຂັ້ນເປັນຕອນກ່ອນຕອບ + ເພີ່ມການເຂົ້າໃຈຄຳຖາມຢ່າງເລິກ
        """
        prompt = f"""ທ່ານເປັນຜູ້ຊ່ວຍ AI ທີ່ມີຄວາມສາມາດເຂົ້າໃຈ ແລະ ວິເຄາະຄຳຖາມຢ່າງເລິກເຊິ່ງ.

ຄຳຖາມ: {question}

ບິຣບົດເພີ່ມເຕີມ: {context}

ກະລຸນາວິເຄາະທີລະຂັ້ນຕອນດັ່ງນີ້:

STEP 1 - ເຂົ້າໃຈຄຳຖາມຢ່າງເລິກເຊິ່ງ (Deep Understanding):
- ລູກຄ້າຖາມຫຍັງ? (ຄຳຖາມຈິງໆ ແມ່ນຫຍັງ?)
- ຈຸດປະສົງຫຼັກຄືຫຍັງ? (ຕ້ອງການທ້າຍທີ່ສຸດຄືຫຍັງ?)
- ມີຄຳສຳຄັນໃດທີ່ຕ້ອງເອົາໃຈໃສ່? (keywords, entities)
- ລູກຄ້າພະຍາຍາມແກ້ບັນຫາຫຍັງ? (underlying issue)
- ມີຄວາມຕ້ອງການເຊື່ອງໄວ້ບໍ່? (hidden needs)

STEP 2 - ວິເຄາະຂໍ້ມູນທີ່ມີຢ່າງຮອບດ້ານ (Comprehensive Data Analysis):
- ມີຂໍ້ມູນໃດທີ່ກ່ຽວຂ້ອງໃນ context?
- ຂໍ້ມູນໃດສຳຄັນທີ່ສຸດສຳລັບການຕອບ?
- ຂໍ້ມູນມາຈາກແຫຼ່ງໃດ? (Database/ຄູ່ມື/ຄວາມຮູ້ທົ່ວໄປ)
- ຂາດຂໍ້ມູນສຳຄັນໃດບໍ່?
- ຄວາມໜ້າເຊື່ອຖືຂອງຂໍ້ມູນເປັນແນວໃດ?

STEP 3 - ວິເຄາະສະຖານະການ (Situation Analysis):
- ສະຖານະການປັດຈຸບັນຂອງລູກຄ້າເປັນແນວໃດ?
- ມີປັດໃຈເສີມໃດທີ່ກ່ຽວຂ້ອງ?
- ອາດມີສາເຫດເລິກໆ ຢູ່ເບື້ອງຫຼັງບໍ່?

STEP 4 - ສ້າງຄຳຕອບເບື້ອງຕົ້ນ + ວິເຄາະຄວາມຖືກຕ້ອງ:
- ຄຳຕອບທີ່ເໝາະສົມທີ່ສຸດຄືຫຍັງ?
- ເປັນຫຍັງຕອບແບບນັ້ນ? (reasoning)
- ຄຳຕອບນີ້ຖືກຕ້ອງຕາມຂໍ້ມູນບໍ່?
- ຄຳຕອບນີ້ຕອບຄຳຖາມໄດ້ຄົບຖ້ວນບໍ່?

STEP 5 - ວິເຄາະບັນຫາທີ່ອາດເກີດ + Solution (Proactive Problem-Solving):
- ລູກຄ້າອາດຈະເຈີບັນຫາອັນໃດຕາມມາ?
- ວິທີແກ້ໄຂແຕ່ລະບັນຫາຄືຫຍັງ? (step-by-step)
- Troubleshooting steps ທີ່ຄວນແນະນຳຄືຫຍັງ?
- Edge cases ທີ່ຄວນເຕືອນລູກຄ້າຄືຫຍັງ?
- ວິທີປ້ອງກັນບັນຫາໃນອະນາຄົດຄືຫຍັງ?

STEP 6 - ສະຫຼຸບຄຳຕອບສຸດທ້າຍ (Final Answer with Complete Solution):
- ຄຳຕອບທີ່ຄົບຖ້ວນ ຊັດເຈນ 
- ມີວິທີແກ້ບັນຫາລະອຽດ ທີ່ປະຕິບັດໄດ້ຈິງ
- ມີການຄິດລ່ວງໜ້າ ປ້ອງກັນບັນຫາ
- ຕອບດ້ວຍຄວາມເຂົ້າໃຈເລິກໃນຄຳຖາມຂອງລູກຄ້າ

⚠️ ສຳຄັນ: ວິເຄາະທຸກຂັ້ນຕອນໃຫ້ລະອຽດ ແລະ ຄິດຢ່າງສະຫຼາດ!"""

        try:
            response = self._call_ai(prompt)
            return ThoughtStep(
                step_number=1,
                thought="Deep Chain of Thought with Proactive Solution Focus",
                reasoning=response,
                confidence=0.90,  # ເພີ່ມຄວາມໜ້າເຊື່ອຖື
                evidence=[context]
            )
        except Exception as e:
            print(f"⚠️ Error in CoT: {e}")
            return None
    
    def multi_perspective_analysis(self, question: str, context: str = "") -> List[str]:
        """
        🔍 ວິເຄາະຫຼາຍມຸມມອງ - Multi-Perspective Analysis
        ເບິ່ງບັນຫາຈາກຫຼາຍມຸມມອງເພື່ອຄວາມຄົບຖ້ວນ
        """
        prompt = f"""ວິເຄາະຄຳຖາມນີ້ຈາກ 3 ມຸມມອງທີ່ແຕກຕ່າງກັນ:

ຄຳຖາມ: {question}
ບິຣບົດ: {context}

📊 ມຸມມອງທີ່ 1 - ການບິຣການລູກຄ້າ:
- ລູກຄ້າຕ້ອງການຫຍັງ?
- ວິທີໃຫ້ການບິຣການທີ່ດີທີ່ສຸດຄືຫຍັງ?
- ລູກຄ້າອາດຈະມີບັນຫາອັນໃດ? → ວິທີແກ້ໄຂລ່ວງໜ້າຄືຫຍັງ?

🔧 ມຸມມອງທີ່ 2 - ວິຊາການ/ເຕັກນິກ:
- ບັນຫາວິຊາການຄືຫຍັງ?
- ວິທີແກ້ໄຂທາງເຕັກນິກຄືຫຍັງ?
- Troubleshooting steps ທີ່ແນະນຳຄືຫຍັງ?

💼 ມຸມມອງທີ່ 3 - ການແກ້ບັນຫາລ່ວງໜ້າ (Proactive):
- ບັນຫາທີ່ອາດເກີດຕາມມາຄືຫຍັງ?
- ວິທີປ້ອງກັນບັນຫາໃນອະນາຄົດຄືຫຍັງ?
- Solution ແບບຍາວນານຄືຫຍັງ?

ກະລຸນາວິເຄາະທຸກມຸມມອງຢ່າງລະອຽດ ພ້ອມໃຫ້ Solution ທີ່ຊັດເຈນ."""

        try:
            response = self._call_ai(prompt)
            perspectives = response.split('\n\n')
            return [p.strip() for p in perspectives if p.strip()]
        except Exception as e:
            print(f"⚠️ Error in Multi-Perspective: {e}")
            return []
    
    def self_reflection_critique(self, answer: str, question: str) -> str:
        """
        🪞 ຕິຊົມຕົວເອງ - Self-Reflection & Critique
        ປະເມີນແລະປັບປຸງຄຳຕອບຂອງຕົວເອງ
        """
        prompt = f"""ທ່ານເປັນຜູ້ວິພາກວິຈານທີ່ມີວິຈາຣນານທີ່ດີ.

ຄຳຖາມເດີມ: {question}
ຄຳຕອບທີ່ສ້າງໄວ້: {answer}

ກະລຸນາປະເມີນຄຳຕອບນີ້ດ້ວຍການຕອບຄຳຖາມຕໍ່ໄປນີ້:

✅ ຈຸດແຂງ:
- ຄຳຕອບນີ້ດີຕອນໃດ?
- ຂໍ້ມູນໃດຖືກຕ້ອງແລະຊັດເຈນ?

⚠️ ຈຸດອ່ອນ:
- ຄຳຕອບນີ້ຂາດຫຍັງ?
- ມີຂໍ້ຜິດພາດໃດບໍ່?
- ບໍ່ຊັດເຈນຕອນໃດ?

🔄 ການປັບປຸງ:
- ຄວນປັບປຸງແນວໃດ?
- ຂໍ້ມູນເພີ່ມເຕີມໃດທີ່ຄວນມີ?
- ວິທີເຮັດໃຫ້ດີຂຶ້ນຄືຫຍັງ?

⭐ ຄະແນນຄວາມເຊື່ອໝັ້ນ: (0-100%)

ກະລຸນາໃຫ້ການວິພາກຢ່າງສົມເຫດສົມຜົນ."""

        try:
            critique = self._call_ai(prompt)
            return critique
        except Exception as e:
            print(f"⚠️ Error in Self-Reflection: {e}")
            return "ບໍ່ສາມາດປະເມີນຄຳຕອບໄດ້"
    
    def deep_contextual_analysis(self, question: str, all_context: Dict[str, Any]) -> str:
        """
        🎯 ວິເຄາະບິຣບົດເຊິງເລິກ - Deep Contextual Analysis
        ເຂົ້າໃຈບິຣບົດຢ່າງເລິກເຊິ່ງກ່ອນຕອບ
        """
        context_summary = json.dumps(all_context, ensure_ascii=False, indent=2)
        
        prompt = f"""ວິເຄາະບິຣບົດທັງໝົດຢ່າງເລິກເຊິ່ງ:

ຄຳຖາມ: {question}

ບິຣບົດທັງໝົດ:
{context_summary}

ກະລຸນາວິເຄາະ:

🔍 1. ວິເຄາະສະຖານະການ:
   - ສະຖານະການປັດຈຸບັນຂອງລູກຄ້າເປັນແນວໃດ?
   - ປັດໃຈສຳຄັນທີ່ກ່ຽວຂ້ອງມີຫຍັງແດ່?

📈 2. ວິເຄາະຄວາມຕ້ອງການ:
   - ຄວາມຕ້ອງການທີ່ແທ້ຈິງຂອງລູກຄ້າຄືຫຍັງ?
   - ບັນຫາຫຼັກທີ່ຕ້ອງແກ້ໄຂຄືຫຍັງ?

💡 3. ວິເຄາະທາງເລືອກ:
   - ມີທາງເລືອກໃນການແກ້ໄຂຫຍັງແດ່?
   - ທາງເລືອກໃດເໝາະສົມທີ່ສຸດ? ເປັນຫຍັງ?

🎯 4. ສະຫຼຸບຄຳແນະນຳ:
   - ຄຳແນະນຳທີ່ຄົບຖ້ວນແລະເປັນປະໂຫຍດທີ່ສຸດ

ໃຫ້ການວິເຄາະທີ່ລະອຽດແລະຊັດເຈນ."""

        try:
            analysis = self._call_ai(prompt)
            return analysis
        except Exception as e:
            print(f"⚠️ Error in Deep Analysis: {e}")
            return "ບໍ່ສາມາດວິເຄາະບິຣບົດໄດ້"
    
    def synthesize_final_answer(self, 
                                question: str,
                                cot_result: ThoughtStep,
                                perspectives: List[str],
                                context_analysis: str,
                                critique: str) -> DeepReasoningResult:
        """
        🎨 ສັງເຄາະຄຳຕອບສຸດທ້າຍ - Synthesize Final Answer
        ລວມຜົນວິເຄາະທັງໝົດເຂົ້າເປັນຄຳຕອບທີ່ສົມບູນແບບ
        """
        prompt = f"""ທ່ານເປັນຜູ້ຊ່ວຍ AI ທີ່ສັງເຄາະຂໍ້ມູນເກັ່ງ.

ຄຳຖາມເດີມ: {question}

ຜົນການວິເຄາະທັງໝົດ:

📊 ການຄິດທີລະຂັ້ນຕອນ:
{cot_result.reasoning if cot_result else "N/A"}

🔍 ມຸມມອງຕ່າງໆ:
{chr(10).join(perspectives) if perspectives else "N/A"}

🎯 ວິເຄາະບິຣບົດ:
{context_analysis}

🪞 ການຕິຊົມ:
{critique}

ກະລຸນາສັງເຄາະທຸກສິ່ງນີ້ເຂົ້າເປັນຄຳຕອບສຸດທ້າຍທີ່:
1. ຊັດເຈນແລະເຂົ້າໃຈງ່າຍ
2. ຄົບຖ້ວນແລະຄອບຄຸມທຸກດ້ານ
3. **ມີ Solution/Troubleshooting ທີ່ຊັດເຈນ ແລະ ປະຕິບັດໄດ້ຈິງ**
4. **ຄິດລ່ວງໜ້າວ່າລູກຄ້າອາດເຈີບັນຫາອັນໃດ ແລະ ໃຫ້ວິທີແກ້**
5. ໃຊ້ພາສາລາວທີ່ສຸພາບແລະເປັນມືອາຊີບ

🎯 ຮູບແບບຄຳຕອບທີ່ຕ້ອງການ:
- Paragraph 1: ຕອບຄຳຖາມໂດຍກົງ
- Paragraph 2: ວິທີແກ້ບັນຫາ/Troubleshooting Steps
- Paragraph 3: ຄຳແນະນຳເພີ່ມເຕີມ/ການປ້ອງກັນບັນຫາໃນອະນາຄົດ

ຄຳຕອບສຸດທ້າຍ:"""

        try:
            final_answer = self._call_ai(prompt, max_tokens=700)  # ເພີ່ມ tokens ສຳລັບ solution
            
            # ສ້າງຜົນລັບທີ່ສົມບູນ
            result = DeepReasoningResult(
                final_answer=final_answer,
                thought_chain=[cot_result] if cot_result else [],
                confidence_score=self._calculate_confidence(final_answer, critique),
                reasoning_path=cot_result.reasoning if cot_result else "",
                alternative_perspectives=perspectives,
                self_critique=critique,
                improvement_suggestions=self._extract_improvements(critique)
            )
            
            return result
            
        except Exception as e:
            print(f"⚠️ Error in Synthesis: {e}")
            # Fallback - ໃຊ້ Hugging Face ໂດຍກົງ
            fallback_answer = generate_huggingface_fallback_response(question)
            return DeepReasoningResult(
                final_answer=fallback_answer,
                thought_chain=[],
                confidence_score=0.7,
                reasoning_path="Fallback to direct HF response",
                alternative_perspectives=[],
                self_critique="Error occurred, used fallback",
                improvement_suggestions=["ລອງໃໝ່ດ້ວຍຄຳຖາມທີ່ສັ້ນກວ່າ"]
            )
    
    def full_deep_reasoning(self, question: str, context: Dict[str, Any] = None) -> DeepReasoningResult:
        """
        🚀 ລະບົບຄິດເຊິງເລິກແບບສົມບູນ - Complete Deep Reasoning System
        
        ນີ້ແມ່ນ Main Function ທີ່ລວມທຸກເທັກນິກການຄິດຂັ້ນສູງ:
        1. Chain of Thought
        2. Multi-Perspective Analysis
        3. Deep Contextual Analysis
        4. Self-Reflection
        5. Final Synthesis
        """
        print(f"\n{'='*70}")
        print(f"🧠 ເລີ່ມລະບົບຄິດວິເຄາະເຊິງເລິກ...")
        print(f"{'='*70}\n")
        
        context = context or {}
        
        # ຂັ້ນຕອນ 1: Chain of Thought
        print("🔗 ຂັ້ນຕອນ 1: ການຄິດທີລະຂັ້ນຕອນ (Chain of Thought)...")
        cot_result = self.chain_of_thought_reasoning(question, str(context))
        
        # ຂັ້ນຕອນ 2: Multi-Perspective Analysis
        print("🔍 ຂັ້ນຕອນ 2: ວິເຄາະຫຼາຍມຸມມອງ (Multi-Perspective)...")
        perspectives = self.multi_perspective_analysis(question, str(context))
        
        # ຂັ້ນຕອນ 3: Deep Contextual Analysis
        print("🎯 ຂັ້ນຕອນ 3: ວິເຄາະບິຣບົດເຊິງເລິກ (Deep Context)...")
        context_analysis = self.deep_contextual_analysis(question, context)
        
        # ສ້າງຄຳຕອບເບື້ອງຕົ້ນ
        preliminary_answer = context_analysis
        
        # ຂັ້ນຕອນ 4: Self-Reflection & Critique
        print("🪞 ຂັ້ນຕອນ 4: ຕິຊົມຕົວເອງ (Self-Reflection)...")
        critique = self.self_reflection_critique(preliminary_answer, question)
        
        # ຂັ້ນຕອນ 5: Final Synthesis
        print("🎨 ຂັ້ນຕອນ 5: ສັງເຄາະຄຳຕອບສຸດທ້າຍ (Synthesis)...")
        final_result = self.synthesize_final_answer(
            question, cot_result, perspectives, context_analysis, critique
        )
        
        print(f"\n✅ ສຳເລັດ! ຄະແນນຄວາມເຊື່ອໝັ້ນ: {final_result.confidence_score:.1%}\n")
        print(f"{'='*70}\n")
        
        # ບັນທຶກປະຫວັດ
        self.reasoning_history.append({
            'question': question,
            'result': final_result,
            'timestamp': datetime.now().isoformat()
        })
        
        return final_result
    
    def _call_ai(self, prompt: str, max_tokens: int = 800) -> str:
        """ເອີ້ນ AI Model ພ້ອມການຈັດການຂໍ້ຜິດພາດ"""
        try:
            response = self.client.chat_completion(
                messages=[
                    {"role": "system", "content": "ທ່ານເປັນ AI ຜູ້ຊ່ວຍທີ່ມີຄວາມສາມາດວິເຄາະເຊິງເລິກສູງ"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,  # ເພີ່ມຄວາມຄິດສ້າງສັນ
                max_tokens=max_tokens
            )
            
            if response and hasattr(response, 'choices') and len(response.choices) > 0:
                return response.choices[0].message.content
            return "ບໍ່ສາມາດສ້າງຄຳຕອບໄດ້"
            
        except Exception as e:
            print(f"⚠️ AI Error: {e}")
            return f"ເກີດຂໍ້ຜິດພາດ: {str(e)}"
    
    def _calculate_confidence(self, answer: str, critique: str) -> float:
        """ຄິດໄລ່ຄະແນນຄວາມເຊື່ອໝັ້ນ"""
        try:
            # ຫາຄະແນນຈາກການຕິຊົມ
            import re
            score_match = re.search(r'(\d+)%', critique)
            if score_match:
                return float(score_match.group(1)) / 100.0
            
            # ປະເມີນຈາກຄວາມຍາວແລະຄຸນນະພາບ
            if len(answer) > 100 and "ຂໍອະໄພ" not in answer:
                return 0.85
            elif len(answer) > 50:
                return 0.70
            else:
                return 0.50
                
        except:
            return 0.75  # Default
    
    def _extract_improvements(self, critique: str) -> List[str]:
        """ດຶງຂໍ້ສະເໜີການປັບປຸງຈາກການຕິຊົມ"""
        improvements = []
        try:
            lines = critique.split('\n')
            in_improvement_section = False
            
            for line in lines:
                if 'ປັບປຸງ' in line or 'ການປັບປຸງ' in line:
                    in_improvement_section = True
                    continue
                    
                if in_improvement_section and line.strip().startswith('-'):
                    improvements.append(line.strip()[1:].strip())
                elif in_improvement_section and '⭐' in line:
                    break
                    
        except:
            pass
            
        return improvements if improvements else ["ປັບປຸງຄວາມຊັດເຈນຂອງຄຳຕອບ"]

# ສ້າງ Instance ຂອງ Deep Reasoning Engine (ຈະຖືກ initialize ຫຼັງຈາກ client ສຳເລັດ)
deep_reasoning_engine = None

# ═══════════════════════════════════════════════════════════════════
# ສິ້ນສຸດ DEEP REASONING SYSTEM
# ═══════════════════════════════════════════════════════════════════

def load_company_manual_from_clickhouse():
    """ໂຫຼດຄູ່ມືບໍລິສັດຈາກ ClickHouse Database"""
    try:
        # ເຊື່ອມຕໍ່ກັບ ClickHouse
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ດຶງຂໍ້ມູນຈາກຕາຕະລາງ (ດຶງເຉພາະຂໍ້ມູນທີ່ບໍ່ຊ້ຳກັນ) - ເພີ່ມ solution ເຂົ້າໄປ
        query = """
        SELECT DISTINCT
            classification_name,
            root_cause,
            solution
        FROM ltcdatabase.callcenter_data
        WHERE classification_name IS NOT NULL 
        AND (root_cause IS NOT NULL OR solution IS NOT NULL)
        AND classification_name != ''
        """
        
        result = client.query(query)
        
        # ແປງຜົນລັບເປັນ dictionary (ຖ້າມີຫຼາຍ solution ສຳລັບ 1 keyword, ເກັບທຸກອັນ)
        company_manual = {}
        for row in result.result_rows:
            keyword = row[0]  # classification_name
            root_cause = row[1] if row[1] else ""  # root_cause
            solution = row[2] if len(row) > 2 and row[2] else ""  # solution
            
            # ລວມ root_cause ແລະ solution ເຂົ້າດ້ວຍກັນ
            combined_solution = ""
            if solution:
                combined_solution = f"✅ ວິທີແກ້: {solution}"
            if root_cause:
                if combined_solution:
                    combined_solution += f"\n📝 ສາເຫດ: {root_cause}"
                else:
                    combined_solution = f"📝 ສາເຫດ: {root_cause}"
            
            if not combined_solution:
                continue
            
            # ຖ້າມີ keyword ນີ້ຢູ່ແລ້ວ, ເພີ່ມ solution ໃໝ່ເຂົ້າໄປ
            if keyword in company_manual:
                # ກວດສອບວ່າ solution ນີ້ຍັງບໍ່ເຄີຍມີ
                if combined_solution not in company_manual[keyword]:
                    company_manual[keyword] += f"\n{combined_solution}"
            else:
                company_manual[keyword] = combined_solution
        
        print(f"✓ ໂຫຼດຂໍ້ມູນຈາກ ClickHouse ສຳເລັດ: {len(company_manual)} ປະເພດບັນຫາ")
        return company_manual
        
    except Exception as e:
        print(f"✗ ເກີດຂໍ້ຜິດພາດໃນການໂຫຼດຂໍ້ມູນຈາກ ClickHouse: {str(e)}")
        # ຖ້າເກີດຂໍ້ຜິດພາດ ໃຊ້ຂໍ້ມູນສຳຮອງ
        return {
            "ໂປຣໂມຊັ່ນ": "ພວກເຮົາມີໂປຣໂມຊັ່ນຫຼຸດ 20% ສຳລັບລູກຄ້າໃໝ່, ສົນໃຈບໍ່?",
            "ບັນຫາການຊຳລະເງິນ": "ກະລຸນາແຈ້ງເລກບັນຊີ ຫຼື ຫຼັກຖານການໂອນ, ທາງເຮົາຈະກວດສອບໃຫ້ທັນທີ.",
        }

def search_packages_by_price(price_range=None, exact_price=None):
    """ຄົ້ນຫາ Package ຈາກ ClickHouse ຕາມລາຄາ"""
    try:
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        if exact_price:
            # ຄົ້ນຫາແບບລາຄາຕົງກັນ
            # ແກ້ໄຂ: price ເປັນ Float64 ຕ້ອງແປງເປັນ String ກ່ອນໃຊ້ toInt64OrNull
            query = f"""
            SELECT DISTINCT
                packagenames,
                toInt64(price) AS price,
                product_offer,
                Vol_MB,
                `type`
            FROM ltcdatabase.super_novar_data
            WHERE (
                toInt64(price) = {exact_price}
                OR replaceRegexpAll(toString(price), '[^0-9]', '') = toString({exact_price})
            )
            AND packagenames IS NOT NULL
            AND packagenames != ''
            LIMIT 10
            """
        elif price_range:
            # ຄົ້ນຫາແບບຊ່ວງລາຄາ - ເອົາແພັກເກັດທີ່ບໍ່ຊ້ຳກັນ ແຕ່ລະລາຄາ 5 ອັນ
            min_price, max_price = price_range
            # ແກ້ໄຂ: price ເປັນ Float64 ແປງເປັນ Int ໂດຍກົງ
            query = f"""
            WITH normalized AS (
                SELECT DISTINCT
                    packagenames,
                    toInt64(price) AS price_int,
                    product_offer,
                    Vol_MB,
                    `type`
                FROM ltcdatabase.super_novar_data
                WHERE packagenames IS NOT NULL
                AND packagenames != ''
            ),
            ranked_packages AS (
                SELECT 
                    packagenames,
                    price_int AS price,
                    product_offer,
                    Vol_MB,
                    `type`,
                    ROW_NUMBER() OVER (PARTITION BY price_int ORDER BY packagenames) AS rn
                FROM normalized
                WHERE price_int >= {min_price} AND price_int <= {max_price}
            )
            SELECT packagenames, price, product_offer, Vol_MB, `type`
            FROM ranked_packages
            WHERE rn <= 5
            ORDER BY price ASC, packagenames ASC
            LIMIT 50
            """
        else:
            # ສະແດງທັງໝົດ (ຈຳກັດ 10 ລາຍການ)
            query = """
            SELECT DISTINCT
                packagenames,
                toInt64(price) AS price,
                product_offer,
                Vol_MB,
                `type`
            FROM ltcdatabase.super_novar_data
            WHERE packagenames IS NOT NULL
            AND packagenames != ''
            ORDER BY price ASC
            LIMIT 10
            """
        
        result = client.query(query)
        
        packages = []
        for row in result.result_rows:
            package_name = row[0]
            price = row[1]
            offer = row[2] if len(row) > 2 else None
            vol_mb = row[3] if len(row) > 3 else None
            ptype = row[4] if len(row) > 4 else None
            packages.append({
                "name": package_name,
                "price": price,
                "offer": offer,
                "volume_mb": vol_mb,
                "type": ptype
            })
        
        return packages
        
    except Exception as e:
        print(f"✗ ເກີດຂໍ້ຜິດພາດໃນການຄົ້ນຫາ Package: {str(e)}")
        return []

def detect_price_query(customer_input):
    """ກວດສອບວ່າລູກຄ້າຖາມກ່ຽວກັບລາຄາ Package ຫຼືບໍ່ - ໃຊ້ Regex ກ່ອນເພື່ອຄວາມແມ່ນຍຳ"""
    # re ຖືກ import ຢູ່ດ້ານເທິງແລ້ວ (line 11)
    
    # ຄຳສຳຄັນທີ່ບອກວ່າເປັນຄຳຖາມກ່ຽວກັບລາຄາ/package
    price_keywords = [
        "ລາຄາ", "ກີບ", "kip", "package", "ແພັກເກັດ", "ແພັກເກດ", 
        "ແນະນຳ", "ມີ", "ຄຸ້ມຄ່າ", "ດີ", "ເໝາະສົມ", "ອັນໄຫນດີ"
    ]
    
    text_lower = customer_input.lower()
    has_price_keyword = any(keyword.lower() in text_lower for keyword in price_keywords)
    
    if not has_price_keyword:
        # ຖ້າບໍ່ມີຄຳສຳຄັນກ່ຽວກັບລາຄາເລີຍ ກໍຄືບໍ່ແມ່ນຄຳຖາມລາຄາ
        return {"is_price_query": False}
    
    try:
        # 🔥 ວິທີ 1: ໃຊ້ REGEX ຊອກຕົວເລກໂດຍກົງ (ໄວ ແລະ ແມ່ນຍຳ 100%)
        # ຊອກຫາຕົວເລກທັງໝົດໃນຂໍ້ຄວາມ (ຮອງຮັບທັງ 50000, 50,000, 50.000)
        number_pattern = r'\d[\d,\.]*'
        numbers_in_text = re.findall(number_pattern, customer_input)
        
        # ແປງເປັນຕົວເລກທີ່ສະອາດ
        cleaned_numbers = []
        for num_str in numbers_in_text:
            try:
                # ເອົາເຄື່ອງໝາຍຈຸດ ແລະ ຄ່າ ອອກ
                clean_num = num_str.replace(',', '').replace('.', '')
                if clean_num.isdigit():
                    cleaned_numbers.append(int(clean_num))
            except:
                continue
        
        if not cleaned_numbers:
            # ບໍ່ມີຕົວເລກເລີຍ - ບໍ່ແມ່ນຄຳຖາມລາຄາ
            return {"is_price_query": False}
        
        # ກວດຫາວ່າເປັນການຖາມແບບຊ່ວງລາຄາ (range) ຫຼື exact price
        range_patterns = [
            r'(\d[\d,\.]*)\s*(?:ຫາ|ເຖິງ|ຫາ|ຫາ|ຮອດ|ຫາຮອດ|-|ถึง|到)\s*(\d[\d,\.]*)',
            r'(\d[\d,\.]*)\s*-\s*(\d[\d,\.]*)',
        ]
        
        for pattern in range_patterns:
            match = re.search(pattern, customer_input)
            if match:
                try:
                    price_min = int(match.group(1).replace(',', '').replace('.', ''))
                    price_max = int(match.group(2).replace(',', '').replace('.', ''))
                    print(f"   ✅ Regex ພົບຊ່ວງລາຄາ: {price_min:,} - {price_max:,} ກີບ")
                    return {
                        "is_price_query": True,
                        "price_range": [price_min, price_max],
                        "query_type": "range"
                    }
                except:
                    pass
        
        # ຖ້າບໍ່ແມ່ນ range ກໍຄືເປັນ exact price
        # ເລືອກຕົວເລກທີ່ໃຫຍ່ທີ່ສຸດ (ປົກກະຕິລາຄາຈະເປັນຕົວເລກທີ່ໃຫຍ່)
        exact_price = max(cleaned_numbers)
        
        # ກວດສອບວ່າຕົວເລກດັ່ງກ່າວສົມເຫດສົມຜົນສຳຫຼັບລາຄາ package ບໍ (100 - 1,000,000 ກີບ)
        if 100 <= exact_price <= 1000000:
            print(f"   ✅ Regex ພົບລາຄາແບບ exact: {exact_price:,} ກີບ")
            return {
                "is_price_query": True,
                "price": exact_price,
                "query_type": "exact"
            }
        else:
            print(f"   ⚠️  ຕົວເລກ {exact_price:,} ບໍ່ຢູ່ໃນຊ່ວງລາຄາທີ່ສົມເຫດສົມຜົນ")
            return {"is_price_query": False}
            
    except Exception as e:
        print(f"   ❌ Regex ເກີດຂໍ້ຜິດພາດ: {str(e)}")
        # ຖ້າ regex ລົ້ມເຫຼວ ກໍໃຊ້ AI ເປັນ fallback
        pass
    
    # 🔥 ວິທີ 2: Fallback - ຖ້າ Regex ລົ້ມເຫຼວ ຈຶ່ງໃຊ້ AI (ຊ້າກວ່າ)
    try:
        print(f"   ⚠️  Fallback ໄປໃຊ້ AI ວິເຄາະ...")
        
        prompt = f"""ວິເຄາະຄຳຖາມຂອງລູກຄ້າ: "{customer_input}"

ລູກຄ້າຖາມກ່ຽວກັບລາຄາ Package ຫຼືບໍ່?

ຖ້າຖາມກ່ຽວກັບລາຄາ, ກະລຸນາຕອບແບບ JSON:
{{
  "is_price_query": true,
  "price": ຕົວເລກລາຄາທີ່ລູກຄ້າຖາມ (ຕົວເລກເຕັມ, ບໍ່ມີເຄື່ອງໝາຍ),
  "query_type": "exact"
}}

ຖ້າບໍ່ແມ່ນ:
{{
  "is_price_query": false
}}

ຕອບພຽງແຕ່ JSON ເທົ່ານັ້ນ:"""
        
        response = generate_content(prompt)
        result_text = response.strip()
        
        # Parse JSON
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()
        
        result_text = result_text.strip()
        if result_text.count('{') > 1:
            start_idx = result_text.find('{')
            brace_count = 0
            end_idx = start_idx
            for i in range(start_idx, len(result_text)):
                if result_text[i] == '{':
                    brace_count += 1
                elif result_text[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i + 1
                        break
            result_text = result_text[start_idx:end_idx]
        
        data = json.loads(result_text)
        print(f"   ✅ AI ວິເຄາະສຳເລັດ: {data}")
        return data
        
    except Exception as e:
        print(f"   ❌ AI Fallback ລົ້ມເຫຼວ: {str(e)}")
        return {"is_price_query": False}

def detect_network_speed_query(text):
    """ກວດສອບວ່າລູກຄ້າຖາມກ່ຽວກັບຄວາມໄວເນັດ ຫຼື Cell ID"""
    try:
        prompt = f"""ວິເຄາະຄຳຖາມຕໍ່ໄປນີ້ວ່າ ຖາມກ່ຽວກັບຄວາມໄວເນັດ, ເນັດຊ້າ, Cell ID, ສັນຍານ ຫຼື ບໍ່?

ຄຳຖາມ: "{text}"

ຖ້າຖາມກ່ຽວກັບເນັດຊ້າ/ເນັດດີ/ຕຳແໜ່ງ Cell ໃຫ້ຕອບ JSON ເທົ່ານັ້ນ:
{{"is_network_query": true, "phone_number": "ເບີໂທ", "query_type": "speed"}}

ຖ້າບໍ່ແມ່ນ:
{{"is_network_query": false}}

ຫ້າມອະທິບາຍ, ຕອບພຽງແຕ່ JSON ເທົ່ານັ້ນ:"""
        
        response = generate_content(prompt)
        result_text = response.strip()
        
        # Parse JSON - ປັບປຸງການ extract JSON
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()
        
        # ລົບຂໍ້ຄວາມທີ່ບໍ່ແມ່ນ JSON
        result_text = result_text.strip()
        if not result_text.startswith("{"):
            # ຫາ JSON ໃນຂໍ້ຄວາມ
            start_idx = result_text.find("{")
            end_idx = result_text.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                result_text = result_text[start_idx:end_idx]
        
        # ຖ້າມີຫຼາຍ JSON object, ເອົາອັນທຳອິດ
        if result_text.count('{') > 1:
            start_idx = result_text.find('{')
            brace_count = 0
            end_idx = start_idx
            for i in range(start_idx, len(result_text)):
                if result_text[i] == '{':
                    brace_count += 1
                elif result_text[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i + 1
                        break
            result_text = result_text[start_idx:end_idx]
        
        data = json.loads(result_text)
        
        # 🔥 Fallback: ຖ້າ AI ບອກ false ແຕ່ພົບ keywords + ເບີໂທ → override ເປັນ true
        if not data.get("is_network_query", False):
            network_keywords = [
                "ເນັດຊ້າ", "ຊ້າ", "ເນັດ", "ຄວາມໄວ", "ສັນຍານ", "cell", "ກວດສອບ", "ກວດ",
                "ບໍ່ໄດ້", "ຂັດຂ້ອງ", "ມີບັນຫາ", "ພັງ", "ເສຍ", "ໂລດ", "ດາວໂຫຼດ", 
                "download", "upload", "4g", "5g", "ຊ້າຈັງ", "ຊ້າຫຼາຍ", "ຊ້າເຖິງ",
                "ຮູ້ສຶກ", "ປະສົບ", "ເຄືອຂ່າຍ", "ອິນເຕີເນັດ", "internet", "network",
                "ຕິດຂັດ", "ບໍ່ສະຖຽນ", "ສະຖຽນ", "unstable", "slow"
            ]
            
            text_lower = text.lower()
            has_keyword = any(kw in text_lower for kw in network_keywords)
            
            # ຫາເບີໂທ
            phone_patterns = [
                r'20\d{8}',      # 20XXXXXXXX
                r'856\d{8,9}',   # 856XXXXXXXX
                r'\d{8,10}'      # XXXXXXXX - XXXXXXXXXX
            ]
            phone_number = None
            for pattern in phone_patterns:
                match = re.search(pattern, text)
                if match:
                    phone_number = match.group()
                    break
            
            # ຖ້າມີທັງ keyword ແລະ ເບີໂທ → override
            if has_keyword and phone_number:
                print(f"   🔥 AI ຕອບ false ແຕ່ພົບ keyword + ເບີ → Override ເປັນ network query!")
                return {
                    "is_network_query": True,
                    "phone_number": phone_number,
                    "query_type": "speed"
                }
        
        return data
        
    except Exception as e:
        print(f"ເກີດຂໍ້ຜິດພາດໃນການວິເຄາະເນັດ: {str(e)}")
        # ລອງວິເຄາະດ້ວຍວິທີງ່າຍໆ (re ຖືກ import ຢູ່ດ້ານເທິງແລ້ວ)
        text_lower = text.lower()
        
        # ຄຳສຳຄັນທີ່ກ່ຽວກັບບັນຫາເນັດ (ຂະຫຍາຍອອກຫຼາຍຂຶ້ນ)
        network_keywords = [
            "ເນັດຊ້າ", "ຊ້າ", "ເນັດ", "ຄວາມໄວ", "ສັນຍານ", 
            "cell", "ຕຣວດ", "ກວດສອບ", "ກວດ",
            "ບໍ່ໄດ້", "ຂັດຂ້ອງ", "ມີບັນຫາ", "ພັງ", "ເສຍ",
            "ໂລດ", "ດາວໂຫຼດ", "download", "upload", "4g", "5g",
            "ຊ້າຈັງ", "ຊ້າຫຼາຍ", "ຊ້າເຖິງ", "ຮູ້ສຶກ", "ປະສົບ"
        ]
        
        is_network = any(word in text_lower for word in network_keywords)
        
        # ຫາເບີໂທ (ຮອງຮັບຫຼາຍຮູບແບບ)
        phone_patterns = [
            r'20\d{8}',      # 2055401214
            r'856\d{8,9}',   # 85655401214
            r'\d{8,10}'      # 55401214 ຫຼື 055401214
        ]
        
        phone_number = ""
        for pattern in phone_patterns:
            phone_match = re.search(pattern, text)
            if phone_match:
                phone_number = phone_match.group(0)
                break
        
        # ຖ້າພົບທັງຄຳສຳຄັນ ແລະ ເບີໂທ → ແມ່ນຄຳຖາມກ່ຽວກັບເນັດ
        if is_network and phone_number:
            print(f"   🎯 ກວດພົບຄຳຖາມເນັດ: เบີ {phone_number}")
            return {"is_network_query": True, "phone_number": phone_number, "query_type": "speed"}
        
        # ຖ້າມີແຕ່ຄຳສຳຄັນ (ບໍ່ມີເບີ) ແຕ່ຖາມກ່ຽວກັບເນັດຊັດເຈນ
        if any(keyword in text_lower for keyword in ["ເນັດຊ້າ", "ກວດສອບເນັດ", "ເນັດມີບັນຫາ"]):
            print(f"   🎯 ກວດພົບຄຳຖາມເນັດ (ບໍ່ມີເບີ)")
            return {"is_network_query": True, "phone_number": "", "query_type": "speed"}
        
        return {"is_network_query": False}

# ໂຫຼດຄູ່ມືບໍລິສັດຈາກ ClickHouse
print("ກຳລັງໂຫຼດຂໍ້ມູນຈາກ ClickHouse...")
company_manual = load_company_manual_from_clickhouse()

# Initialize AI API (Hugging Face)
print("ກຳລັງຕັ້ງຄ່າ AI Model (Gemma-SEA-LION-v4-27B-IT)...")

# ຕັ້ງຄ່າ Hugging Face Inference Client
HF_TOKEN = os.environ.get("HF_TOKEN")  # ຕ້ອງຕັ້ງຄ່າ environment variable HF_TOKEN
if not HF_TOKEN:
    raise ValueError("ກະລຸນາຕັ້ງຄ່າ HF_TOKEN environment variable")

client = InferenceClient(
    model="aisingapore/Gemma-SEA-LION-v4-27B-IT",
    token=HF_TOKEN
)

# ໃຊ້ Model: aisingapore/Gemma-SEA-LION-v4-27B-IT
MODEL_NAME = "aisingapore/Gemma-SEA-LION-v4-27B-IT"

# 🧠 Initialize Deep Reasoning Engine - ລະບົບຄິດເຊິງເລິກ
print("🧠 ກຳລັງເປີດໃຊ້ລະບົບຄິດວິເຄາະເຊິງເລິກ (Deep Reasoning Engine)...")
deep_reasoning_engine = DeepReasoningEngine(client)
print("✅ ລະບົບຄິດເຊິງເລິກພ້ອມໃຊ້ງານ!")

# Helper function ສຳລັບເອີ້ນ Hugging Face API
def generate_content(prompt):
    """ເອີ້ນ Gemma-SEA-LION-v3-9B-IT API (Hugging Face)"""
    try:
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": "ທ່ານເປັນ AI ຜູ້ຊ່ວຍທີ່ເກັ່ງພາສາລາວ ສຳລັບ Call Center ຂອງ LTC"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1200  # ເພີ່ມຂຶ້ນເປັນ 1200 ເພື່ອໃຫ້ຕອບໄດ້ຄົບຖ້ວນ (ເດີມແມ່ນ 500)
        )
        
        # Debug: ກວດສອບວ່າມີ response ບໍ່
        if not response or not hasattr(response, 'choices') or len(response.choices) == 0:
            print(f"⚠️  Warning: Empty response from API")
            return "ຂໍອະໄພ, ລະບົບບໍ່ສາມາດສ້າງຄຳຕອບໄດ້ໃນຕອນນີ້"
        
        content = response.choices[0].message.content
        if not content:
            print(f"⚠️  Warning: Empty content from API")
            return "ຂໍອະໄພ, ລະບົບບໍ່ສາມາດສ້າງຄຳຕອບໄດ້ໃນຕອນນີ້"
            
        return content
        
    except Exception as e:
        error_msg = str(e)
        print(f"✗ ເກີດຂໍ້ຜິດພາດໃນການເອີ້ນ AI API: {error_msg}")
        
        # ຖ້າເປັນ token limit error ໃຫ້ແຈ້ງຊັດເຈນ
        if "max_tokens" in error_msg or "too large" in error_msg:
            return "ຂໍອະໄພ, ຄຳຖາມຍາວເກີນໄປ. ກະລຸນາຖາມໃນຮູບແບບທີ່ສັ້ນກວ່ານີ້."
        
        return f"ຂໍອະໄພ, ເກີດຂໍ້ຜິດພາດ: {error_msg}"

# CRM Simulation ດ້ວຍ SQLite
conn = sqlite3.connect('crm_lao.db')
cursor = conn.cursor()
cursor.execute('''CREATE TABLE IF NOT EXISTS cases
                  (id INTEGER PRIMARY KEY, timestamp TEXT, summary TEXT, sentiment TEXT)''')
conn.commit()

def speech_to_text():
    """ແປງສຽງເປັນຂໍ້ຄວາມ (Lao Speech to Text) ດ້ວຍ Google Speech Recognition"""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("ກຳລັງຟັງລູກຄ້າ... (ເວົ້າພາສາລາວໄດ້ເລີຍ)")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        audio = recognizer.listen(source)
    
    try:
        # ໃຊ້ Google Speech Recognition (Free) ດ້ວຍພາສາລາວ
        text = recognizer.recognize_google(audio, language="lo-LA")
        return text
    except sr.UnknownValueError:
        return "ບໍ່ສາມາດເຂົ້າໃຈສຽງໄດ້, ກະລຸນາລອງໃໝ່"
    except sr.RequestError as e:
        return f"ເກີດຂໍ້ຜິດພາດໃນການເຊື່ອມຕໍ່: {str(e)}"
    except Exception as e:
        return f"ເກີດຂໍ້ຜິດພາດ: {str(e)}"

def search_similar_complaints(customer_input, limit=5):
    """ຄົ້ນຫາບັນຫາ/complaint ທີ່ຄ້າຍຄືກັນຈາກ callcenter_data"""
    try:
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ດຶງຂໍ້ມູນບັນຫາທີ່ມີ description, root_cause ແລະ solution
        query = f"""
        SELECT DISTINCT
            classification_name,
            description,
            root_cause,
            solution
        FROM ltcdatabase.callcenter_data
        WHERE classification_name IS NOT NULL 
        AND description IS NOT NULL
        AND (root_cause IS NOT NULL OR solution IS NOT NULL)
        AND classification_name != ''
        AND description != ''
        LIMIT 100
        """
        
        result = client.query(query)
        
        if not result.result_rows:
            return []
        
        # ໃຊ້ AI ເພື່ອຄົ້ນຫາບັນຫາທີ່ກ່ຽວຂ້ອງ
        complaints_list = []
        for row in result.result_rows[:50]:  # ຈຳກັດ 50 ລາຍການເພື່ອປ້ອງກັນ token limit
            classification = row[0]
            description = row[1][:100] if len(str(row[1])) > 100 else row[1]  # ຕັດສັ້ນ
            complaints_list.append(f"{classification}: {description}")
        
        complaints_text = "\n".join([f"{i+1}. {c}" for i, c in enumerate(complaints_list)])
        
        # ໃຊ້ AI ຄົ້ນຫາບັນຫາທີ່ກ່ຽວຂ້ອງ
        search_prompt = f"""ວິເຄາະຄຳຖາມລູກຄ້າ: "{customer_input}"

ລາຍການບັນຫາຈາກ Call Center:
{complaints_text}

ເລືອກ 3-5 ບັນຫາທີ່ກ່ຽວຂ້ອງທີ່ສຸດກັບຄຳຖາມລູກຄ້າ.
ຕອບເປັນຕົວເລກລຳດັບເທົ່ານັ້ນ (ເຊັ່ນ: 1, 5, 12)

ລຳດັບບັນຫາທີ່ກ່ຽວຂ້ອງ:"""
        
        try:
            response = generate_content(search_prompt)
            # ດຶງຕົວເລກອອກມາ
            numbers = re.findall(r'\d+', response)
            selected_indices = [int(n) - 1 for n in numbers if int(n) <= len(complaints_list)][:limit]
            
            # ດຶງຂໍ້ມູນທີ່ກ່ຽວຂ້ອງ
            relevant_complaints = []
            for idx in selected_indices:
                if 0 <= idx < len(result.result_rows[:50]):
                    row = result.result_rows[idx]
                    relevant_complaints.append({
                        "classification": row[0],
                        "description": row[1],
                        "root_cause": row[2] if row[2] else "",
                        "solution": row[3] if len(row) > 3 and row[3] else ""
                    })
            
            return relevant_complaints
            
        except Exception as e:
            print(f"⚠️ ບໍ່ສາມາດວິເຄາະດ້ວຍ AI: {e}")
            # Fallback: ເອົາລາຍການທຳອິດ
            return [{
                "classification": row[0],
                "description": row[1],
                "root_cause": row[2] if row[2] else "",
                "solution": row[3] if len(row) > 3 and row[3] else ""
            } for row in result.result_rows[:limit]]
        
    except Exception as e:
        print(f"✗ ເກີດຂໍ້ຜິດພາດໃນການຄົ້ນຫາ complaints: {str(e)}")
        return []

def find_relevant_solutions(customer_input, company_manual, top_k=3):
    """ຄົ້ນຫາວິທີແກ້ໄຂທີ່ກ່ຽວຂ້ອງທີ່ສຸດດ້ວຍ AI (Semantic Search)"""
    try:
        # ຈຳກັດ keyword list ເພື່ອປ້ອງກັນ token limit (ເອົາ 20 ລາຍການແຮກ)
        limited_keys = list(company_manual.keys())[:20]
        keyword_list = "\n".join([f"- {k[:80]}" for k in limited_keys])  # ຕັດແຕ່ລະ keyword ສູງສຸດ 80 ຕົວອັກສອນ
        
        analysis_prompt = f"""ວິເຄາະຄຳຖາມຂອງລູກຄ້າ: "{customer_input}"

ລາຍການປະເພດບັນຫາທີ່ມີໃນລະບົບ:
{keyword_list}

ກະລຸນາເລືອກ 3-5 ປະເພດບັນຫາທີ່ກ່ຽວຂ້ອງກັບຄຳຖາມລູກຄ້າຫຼາຍທີ່ສຸດ.
ຕອບແບບລາຍການສັ້ນໆ, ແຕ່ລະບັນທັດ 1 ແຖວ, ບໍ່ຕ້ອງອະທິບາຍ.
ຖ້າບໍ່ແນ່ໃຈ ໃຫ້ເລືອກທີ່ໃກ້ຄຽງທີ່ສຸດ.

ປະເພດບັນຫາທີ່ກ່ຽວຂ້ອງ:"""
        
        response = generate_content(analysis_prompt)
        matched_keywords = response.strip().split('\n')
        
        # ເກັບວິທີແກ້ໄຂທີ່ກ່ຽວຂ້ອງ
        relevant_solutions = []
        for line in matched_keywords[:top_k]:
            # ທຳຄວາມສະອາດຂໍ້ຄວາມ
            keyword = line.strip().replace('- ', '').replace('* ', '').replace('• ', '')
            
            # ຄົ້ນຫາໃນ manual
            for k, v in company_manual.items():
                if keyword.lower() in k.lower() or k.lower() in keyword.lower():
                    relevant_solutions.append(f"ບັນຫາ: {k}\nວິທີແກ້: {v}")
                    break
        
        return relevant_solutions if relevant_solutions else []
        
    except Exception as e:
        print(f"ເກີດຂໍ້ຜິດພາດໃນການວິເຄາະ: {str(e)}")
        return []

def check_phone_history(msisdn):
    """ກວດສອບປະຫວັດບັນຫາຂອງເບີໂທຈາກ ClickHouse"""
    try:
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ລອງຄົ້ນຫາທັງແບບມີ 20 ແລະ ບໍ່ມີ 20 ຂ້າງໜ້າ
        patterns = [
            msisdn,                    # 55401214
            f"20{msisdn}",            # 2055401214
            f"856{msisdn}",           # 85655401214
            msisdn[2:] if msisdn.startswith("20") else None,  # ຖ້າເລີ່ມດ້ວຍ 20 ໃຫ້ຕັດອອກ
            msisdn[3:] if msisdn.startswith("856") else None  # ຖ້າເລີ່ມດ້ວຍ 856 ໃຫ້ຕັດອອກ
        ]
        patterns = [p for p in patterns if p]  # ເອົາພຽງ pattern ທີ່ບໍ່ແມ່ນ None
        
        # ສ້າງເງື່ອນໄຂ WHERE ທີ່ຄົ້ນຫາທຸກ pattern
        where_conditions = " OR ".join([f"msisdn = '{p}'" for p in patterns])
        
        # ດຶງປະຫວັດບັນຫາຂອງເບີນີ້
        query = f"""
        SELECT msisdn, description
        FROM ltcdatabase.callcenter_data
        WHERE ({where_conditions})
        AND description IS NOT NULL
        AND description != ''
        LIMIT 10
        """
        
        result = client.query(query)
        
        if result.result_rows:
            history = []
            for i, row in enumerate(result.result_rows, 1):
                phone = row[0]
                desc = row[1]
                history.append(f"{i}. {desc}")
            return history
        else:
            return None
            
    except Exception as e:
        print(f"✗ ເກີດຂໍ້ຜິດພາດໃນການກວດສອບປະຫວັດເບີ: {str(e)}")
        return None

def check_phone_location(msisdn):
    """ກວດສອບທີ່ຢູ່ຂອງເບີໂທ (ບ້ານ/ເມືອງ/ແຂວງ) - ເອົາຄ່າທີ່ປາກົດຫຼາຍທີ່ສຸດ"""
    try:
        client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ລອງຄົ້ນຫາທັງແບບມີ 20 ແລະ ບໍ່ມີ 20 ຂ້າງໜ້າ
        patterns = [
            msisdn,                    # 55401214
            f"20{msisdn}",            # 2055401214
            f"856{msisdn}",           # 85655401214
            msisdn[2:] if msisdn.startswith("20") else None,  # ຖ້າເລີ່ມດ້ວຍ 20 ໃຫ້ຕັດອອກ
            msisdn[3:] if msisdn.startswith("856") else None  # ຖ້າເລີ່ມດ້ວຍ 856 ໃຫ້ຕັດອອກ
        ]
        patterns = [p for p in patterns if p]  # ເອົາພຽງ pattern ທີ່ບໍ່ແມ່ນ None
        
        # ສ້າງເງື່ອນໄຂ WHERE ທີ່ຄົ້ນຫາທຸກ pattern
        where_conditions = " OR ".join([f"msisdn = '{p}'" for p in patterns])
        
        # ດຶງທີ່ຢູ່ທີ່ປາກົດຫຼາຍທີ່ສຸດ (Mode)
        query = f"""
        SELECT 
            msisdn,
            DNAME,
            Province,
            Village,
            COUNT(*) as freq
        FROM ltcdatabase.super_novar_data
        WHERE ({where_conditions})
        AND DNAME IS NOT NULL
        AND Province IS NOT NULL
        GROUP BY msisdn, DNAME, Province, Village
        ORDER BY freq DESC
        LIMIT 1
        """
        
        result = client.query(query)
        
        if result.result_rows:
            row = result.result_rows[0]
            location = {
                "msisdn": row[0],
                "district": row[1],  # ເມືອງ
                "province": row[2],  # ແຂວງ
                "village": row[3] if row[3] else "ບໍ່ມີຂໍ້ມູນ",  # ບ້ານ
                "frequency": row[4]  # ຄວາມຖີ່
            }
            return location
        else:
            return None
            
    except Exception as e:
        print(f"✗ ເກີດຂໍ້ຜິດພາດໃນການກວດສອບທີ່ຢູ່: {str(e)}")
        return None

def detect_phone_query(customer_input):
    """ກວດສອບວ່າລູກຄ້າຖາມກ່ຽວກັບເບີໂທບໍ່"""
    try:
        prompt = f"""ວິເຄາະຄຳຖາມຂອງລູກຄ້າ: "{customer_input}"

ລູກຄ້າຖາມກ່ຽວກັບເບີໂທບໍ່?

ຖ້າລູກຄ້າຖາມກ່ຽວກັບເບີໂທ, ກະລຸນາຕອບແບບ JSON:
{{
  "is_phone_query": true,
  "phone_number": "ເບີໂທທີ່ລູກຄ້າຖາມ (ຕົວເລກເທົ່ານັ້ນ)",
  "query_type": "history" ຫຼື "location" ຫຼື "both"
}}

ປະເພດຄຳຖາມ:
- "history": ຖາມປະຫວັດບັນຫາ, ປະຫວັດການໂທ, ເຄີຍມີບັນຫາຫຍັງ, ເຄີຍໂທເຂົ້າມາບໍ່, ເຄີຍຕິດຕໍ່ Call Center ບໍ່
- "location": ຖາມທີ່ຢູ່, ບ້ານ, ເມືອງ, ແຂວງ
- "both": ຖາມທັງສອງຢ່າງ

ຄຳສຳຄັນສຳລັບ "history":
- ປະຫວັດ, ເຄີຍ, ໂທເຂົ້າມາ, ຕິດຕໍ່, Call Center, callcenter, ຮ້ອງທຸກ, ແຈ້ງບັນຫາ

ຖ້າບໍ່ແມ່ນຄຳຖາມກ່ຽວກັບເບີໂທ:
{{
  "is_phone_query": false
}}

ຕອບພຽງແຕ່ JSON ເທົ່ານັ້ນ:"""
        
        response = generate_content(prompt)
        result_text = response.strip()
        
        # Parse JSON - ປັບປຸງການ extract JSON
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()
        
        # ລົບຂໍ້ຄວາມທີ່ບໍ່ແມ່ນ JSON
        result_text = result_text.strip()
        if not result_text.startswith("{"):
            start_idx = result_text.find("{")
            end_idx = result_text.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                result_text = result_text[start_idx:end_idx]
        
        # ຖ້າມີຫຼາຍ JSON object, ເອົາອັນທຳອິດ
        if result_text.count('{') > 1:
            start_idx = result_text.find('{')
            brace_count = 0
            end_idx = start_idx
            for i in range(start_idx, len(result_text)):
                if result_text[i] == '{':
                    brace_count += 1
                elif result_text[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i + 1
                        break
            result_text = result_text[start_idx:end_idx]
        
        data = json.loads(result_text)
        return data
        
    except Exception as e:
        print(f"ເກີດຂໍ້ຜິດພາດໃນການວິເຄາະ: {str(e)}")
        return {"is_phone_query": False}

def check_data_usage_pattern(phone_number):
    """ກວດສອບພຶດຕິກຳການໃຊ້ເນັດ - ວ່າໃຊ້ເຍີະບໍ່ ຫມົດໄວບໍ່"""
    try:
        ch_client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ປັບຮູບແບບເບີໂທ
        msisdn = phone_number.strip()
        patterns = [
            msisdn,
            f"20{msisdn}" if not msisdn.startswith("20") else msisdn,
            f"856{msisdn}" if not msisdn.startswith("856") else msisdn,
            msisdn[2:] if msisdn.startswith("20") else None,
            msisdn[3:] if msisdn.startswith("856") else None
        ]
        patterns = [p for p in patterns if p]
        where_conditions = " OR ".join([f"phone_number = '{p}'" for p in patterns])
        
        # Query การใช้งาน Data ย้อนหลัง 7 วัน - ໃຊ້ຕາຕະລາງ Epc_data_usage
        query = f"""
        SELECT 
            toDate(adate) as date,
            SUM(data_volume) as daily_usage,
            COUNT(*) as session_count
        FROM datamart.Epc_data_usage
        WHERE ({where_conditions})
        AND toDate(adate) >= today() - 7
        GROUP BY date
        ORDER BY date DESC
        LIMIT 7
        """
        
        result = ch_client.query(query)
        
        if result.row_count == 0:
            return {"found": False, "message": "ບໍ່ພົບຂໍ້ມູນການໃຊ້ Data"}
        
        daily_data = []
        total_usage = 0
        for row in result.result_rows:
            date, usage, sessions = row
            daily_data.append({
                "date": str(date),
                "usage": round(usage, 2) if usage else 0,
                "sessions": sessions
            })
            total_usage += usage if usage else 0
        
        # คำนวณค่าเฉลี่ย
        avg_daily = total_usage / len(daily_data) if daily_data else 0
        max_daily = max([d["usage"] for d in daily_data]) if daily_data else 0
        
        # ประเมินว่าใช้มากหรือน้อย (ປັບເງື่ອນໄຂຕາມຫນ່ວຍຂອງ database)
        if avg_daily > 500000000:  # > 500 MB ໃນຫນ່ວຍ bytes
            usage_level = "ໃຊ້ເນັດເຍີະຫຼາຍ (Heavy User)"
        elif avg_daily > 200000000:  # > 200 MB
            usage_level = "ໃຊ້ເນັດປານກາງ (Medium User)"
        elif avg_daily > 50000000:  # > 50 MB
            usage_level = "ໃຊ້ເນັດປົກກະຕິ (Normal User)"
        else:
            usage_level = "ໃຊ້ເນັດນ້ອຍ (Light User)"
        
        return {
            "found": True,
            "phone_number": phone_number,
            "daily_data": daily_data,
            "avg_daily": round(avg_daily, 2),
            "max_daily": round(max_daily, 2),
            "total_7days": round(total_usage, 2),
            "usage_level": usage_level,
            "total_sessions": sum([d["sessions"] for d in daily_data])
        }
        
    except Exception as e:
        print(f"ເກີດຂໍ້ຜິດພາດໃນການກວດ Data Usage: {str(e)}")
        return {"found": False, "message": f"ເກີດຂໍ້ຜິດພາດ: {str(e)}"}

def check_refill_history(phone_number):
    """ກວດສອບປະຫວັດການເຕີມເງິນ - ເຕີມບໍ່ຫຼາຍແນ່ ເຕີມຜ່ານຊ່ອງທາງໃດ"""
    try:
        ch_client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ປັບຮູບແບບເບີໂທ
        msisdn = phone_number.strip()
        patterns = [
            msisdn,
            f"20{msisdn}" if not msisdn.startswith("20") else msisdn,
            f"856{msisdn}" if not msisdn.startswith("856") else msisdn,
            msisdn[2:] if msisdn.startswith("20") else None,
            msisdn[3:] if msisdn.startswith("856") else None
        ]
        patterns = [p for p in patterns if p]
        where_conditions = " OR ".join([f"phone_number = '{p}'" for p in patterns])
        
        # Query ประวัติเติมเงิน 30 วันย้อนหลัง - ປັບຊື່ field ໃຫ້ຖືກຕ້ອງ
        query = f"""
        SELECT 
            toDate(refill_date) as date,
            refill_amount,
            refill_channel
        FROM ltcdatabase.cbs_refill
        WHERE ({where_conditions})
        AND toDate(refill_date) >= today() - 30
        ORDER BY refill_date DESC
        LIMIT 10
        """
        
        result = ch_client.query(query)
        
        if result.row_count == 0:
            return {"found": False, "message": "ບໍ່ພົບປະຫວັດການເຕີມເງິນ"}
        
        refills = []
        total_amount = 0
        channels = {}
        
        for row in result.result_rows:
            date, amount, channel = row
            refills.append({
                "date": str(date),
                "amount": amount,
                "channel": channel if channel else "Unknown"
            })
            total_amount += amount if amount else 0
            ch = channel if channel else "Unknown"
            channels[ch] = channels.get(ch, 0) + 1
        
        # หาช่องทางที่ใช้บ่อยที่สุด
        most_used_channel = max(channels.items(), key=lambda x: x[1])[0] if channels else "Unknown"
        
        return {
            "found": True,
            "phone_number": phone_number,
            "refills": refills,
            "total_refills": len(refills),
            "total_amount": total_amount,
            "avg_amount": round(total_amount / len(refills), 2) if refills else 0,
            "most_used_channel": most_used_channel,
            "channels": channels
        }
        
    except Exception as e:
        print(f"ເກີດຂໍ້ຜິດພາດໃນການກວດປະຫວັດເຕີມເງິນ: {str(e)}")
        return {"found": False, "message": f"ເກີດຂໍ້ຜິດພາດ: {str(e)}"}

def get_recommended_packages(phone_number):
    """ແນະນຳ Package ທີ່ເໝາະສົມຕາມພຶດຕິກຳລູກຄ້າ"""
    try:
        ch_client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ປັບຮູບແບບເບີໂທ
        msisdn = phone_number.strip()
        patterns = [
            msisdn,
            f"20{msisdn}" if not msisdn.startswith("20") else msisdn,
            f"856{msisdn}" if not msisdn.startswith("856") else msisdn,
            msisdn[2:] if msisdn.startswith("20") else None,
            msisdn[3:] if msisdn.startswith("856") else None
        ]
        patterns = [p for p in patterns if p]
        where_conditions = " OR ".join([f"phone_number = '{p}'" for p in patterns])
        
        # ດູ Package ທີ່ລູກຄ້າໃຊ້ບ່ອຍທີ່ສຸດ - ປັບຊື່ field ໃຫ້ຖືກຕ້ອງ
        query = f"""
        SELECT 
            product_name,
            COUNT(*) as usage_count,
            AVG(price) as avg_price
        FROM ltcdatabase.most_used_product_per_customer
        WHERE ({where_conditions})
        GROUP BY product_name
        ORDER BY usage_count DESC
        LIMIT 5
        """
        
        result = ch_client.query(query)
        
        if result.row_count == 0:
            return {"found": False, "message": "ບໍ່ພົບປະຫວັດການໃຊ້ Package"}
        
        favorite_packages = []
        for row in result.result_rows:
            product, count, price = row
            favorite_packages.append({
                "product_name": product,
                "usage_count": count,
                "avg_price": round(price, 2) if price else 0
            })
        
        return {
            "found": True,
            "phone_number": phone_number,
            "favorite_packages": favorite_packages
        }
        
    except Exception as e:
        print(f"ເກີດຂໍ້ຜິດພາດໃນການຄົ້ນຫາ Package: {str(e)}")
        return {"found": False, "message": f"ເກີດຂໍ້ຜິດພາດ: {str(e)}"}

def check_network_speed(phone_number):
    """ກວດສອບຄວາມໄວເນັດ ແລະ Cell ID ຂອງເບີໂທ"""
    try:
        # ສ້າງ ClickHouse client
        ch_client = clickhouse_connect.get_client(
            host=CLICKHOUSE_HOST,
            port=CLICKHOUSE_PORT,
            username=CLICKHOUSE_USER,
            password=CLICKHOUSE_PASSWORD,
            database=CLICKHOUSE_DATABASE
        )
        
        # ປັບຮູບແບບເບີໂທ
        msisdn = phone_number.strip()
        patterns = [
            msisdn,
            f"20{msisdn}" if not msisdn.startswith("20") else msisdn,
            f"856{msisdn}" if not msisdn.startswith("856") else msisdn,
            msisdn[2:] if msisdn.startswith("20") else None,
            msisdn[3:] if msisdn.startswith("856") else None
        ]
        patterns = [p for p in patterns if p]
        
        # Query ຂໍ້ມູນການໃຊ້ງານ 2 ວັນຍ້ອນຫຼັງ
        where_conditions = " OR ".join([f"phone_number = '{p}'" for p in patterns])
        
        query = f"""
        SELECT 
            adate,
            hour,
            phone_number,
            cellid,
            cell_name,
            province,
            district,
            village,
            network
        FROM datamart.Epc_data_usage
        WHERE ({where_conditions})
        AND toDate(adate) >= today() - 2
        ORDER BY adate DESC, hour DESC
        LIMIT 1000
        """
        
        result = ch_client.query(query)
        
        if result.row_count == 0:
            return {"found": False, "message": "ບໍ່ພົບຂໍ້ມູນການໃຊ້ງານເນັດຂອງເບີນີ້"}
        
        # ວິເຄາະຊ່ວງເວລາທີ່ໃຊ້ງານຫຼາຍທີ່ສຸດ
        hour_usage = {}
        cell_usage = {}
        latest_location = None
        
        for row in result.result_rows:
            adate, hour, phone, cellid, cell_name, province, district, village, network = row
            
            # แปลง hour เป็น int (ในกรณีที่เป็น string)
            try:
                hour_int = int(hour) if isinstance(hour, str) else hour
            except:
                hour_int = 0
            
            # นับการใช้งานแต่ละชั่วโมง
            hour_key = f"{adate} {hour_int:02d}:00"
            hour_usage[hour_key] = hour_usage.get(hour_key, 0) + 1
            
            # นับการใช้งานแต่ละ Cell
            if cellid and cell_name:
                cell_key = f"{cell_name} ({cellid})"
                if cell_key not in cell_usage:
                    cell_usage[cell_key] = {
                        "count": 0,
                        "province": province,
                        "district": district,
                        "village": village,
                        "network": network,
                        "cell_name": cell_name
                    }
                cell_usage[cell_key]["count"] += 1
            
            # เก็บตำแหน่งล่าสุด
            if not latest_location and cell_name:
                latest_location = {
                    "cell_name": cell_name,
                    "cellid": cellid,
                    "province": province,
                    "district": district,
                    "village": village,
                    "network": network
                }
        
        # หาชั่วโมงที่ใช้งานมากที่สุด (Top 3)
        top_hours = sorted(hour_usage.items(), key=lambda x: x[1], reverse=True)[:3]
        
        # หา Cell ที่ใช้งานมากที่สุด (Top 3)
        top_cells = sorted(cell_usage.items(), key=lambda x: x[1]["count"], reverse=True)[:3]
        
        # ======= ເພີ່ມ: ຄົ້ນຫາ Cell ໃກ້ຄຽງທີ່ວ່າງກວ່າ =======
        nearby_cells = []
        if top_cells:
            # ເອົາ Cell ທີ່ໃຊ້ງານຫຼາຍທີ່ສຸດ
            busiest_cell_name = top_cells[0][1]["cell_name"]
            busiest_count = top_cells[0][1]["count"]
            
            # ດຶງຊື່ພື້ນທີ່ຫຼັກ (ເຊັ່ນ: VTE_PHONTHONG_)
            cell_prefix = busiest_cell_name.split("_")[:2]  # ເອົາ 2 ສ່ວນແຮກ
            if len(cell_prefix) >= 2:
                area_prefix = "_".join(cell_prefix) + "_"  # VTE_PHONTHONG_
                
                # ຄົ້ນຫາ Cell ອື່ນໆ ໃນເຂດດຽວກັນ
                nearby_query = f"""
                SELECT 
                    cell_name,
                    COUNT(DISTINCT phone_number) as user_count,
                    province,
                    district,
                    village
                FROM datamart.Epc_data_usage
                WHERE cell_name LIKE '{area_prefix}%'
                AND toDate(adate) >= today() - 1
                GROUP BY cell_name, province, district, village
                HAVING user_count < {busiest_count}
                ORDER BY user_count ASC
                LIMIT 5
                """
                
                nearby_result = ch_client.query(nearby_query)
                
                for row in nearby_result.result_rows:
                    cell_name, user_count, province, district, village = row
                    if cell_name != busiest_cell_name:  # ບໍ່ສະແດງ Cell ປັດຈຸບັນ
                        nearby_cells.append({
                            "cell_name": cell_name,
                            "user_count": user_count,
                            "province": province,
                            "district": district,
                            "village": village,
                            "congestion_ratio": round((user_count / busiest_count) * 100, 1) if busiest_count > 0 else 0
                        })
        
        return {
            "found": True,
            "phone_number": phone_number,
            "total_records": result.row_count,
            "peak_hours": [{"time": h[0], "usage_count": h[1]} for h in top_hours],
            "top_cells": [
                {
                    "cell": k,
                    "usage_count": v["count"],
                    "province": v["province"],
                    "district": v["district"],
                    "village": v["village"],
                    "network": v["network"]
                } for k, v in top_cells
            ],
            "latest_location": latest_location,
            "nearby_cells": nearby_cells  # ເພີ່ມຂໍ້ມູນ Cell ໃກ້ຄຽງ
        }
        
    except Exception as e:
        print(f"ເກີດຂໍ້ຜິດພາດໃນການກວດສອບເນັດ: {str(e)}")
        return {"found": False, "message": f"ເກີດຂໍ້ຜິດພາດ: {str(e)}"}

def suggest_reply_with_deep_reasoning(customer_input: str, conversation_history: str = "", 
                                     all_context: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    🚀 ສ້າງຄຳຕອບດ້ວຍລະບົບຄິດເຊິງເລິກ - Deep Reasoning Response
    
    ລະບົບນີ້ໃຊ້ເທັກນິກການຄິດຂັ້ນສູງເພື່ອສ້າງຄຳຕອບທີ່ດີທີ່ສຸດ:
    - Chain of Thought (CoT)
    - Multi-Perspective Analysis
    - Self-Reflection & Critique
    - Context-Aware Deep Analysis
    
    Returns:
        Dict ທີ່ປະກອບດ້ວຍ final_answer, confidence, reasoning_path, etc.
    """
    global deep_reasoning_engine
    
    if deep_reasoning_engine is None:
        print("⚠️ Deep Reasoning Engine ບໍ່ໄດ້ເປີດໃຊ້, ໃຊ້ວິທີປົກກະຕິແທນ...")
        return {
            "final_answer": suggest_reply_with_gemini(customer_input, conversation_history),
            "confidence": 0.7,
            "reasoning_type": "standard"
        }
    
    try:
        # ກະກຽມ Context ທັງໝົດ
        full_context = all_context or {}
        full_context.update({
            "customer_question": customer_input,
            "conversation_history": conversation_history,
            "company_manual_available": len(company_manual) > 0,
            "timestamp": datetime.now().isoformat()
        })
        
        # ໃຊ້ Deep Reasoning Engine
        reasoning_result = deep_reasoning_engine.full_deep_reasoning(
            question=customer_input,
            context=full_context
        )
        
        # ສ້າງຜົນລັບ
        return {
            "final_answer": reasoning_result.final_answer,
            "confidence": reasoning_result.confidence_score,
            "reasoning_path": reasoning_result.reasoning_path,
            "alternative_views": reasoning_result.alternative_perspectives,
            "self_critique": reasoning_result.self_critique,
            "improvements": reasoning_result.improvement_suggestions,
            "reasoning_type": "deep_reasoning"
        }
        
    except Exception as e:
        print(f"⚠️ ເກີດຂໍ້ຜິດພາດໃນ Deep Reasoning: {e}")
        # Fallback ກັບວິທີປົກກະຕິ
        return {
            "final_answer": suggest_reply_with_gemini(customer_input, conversation_history),
            "confidence": 0.6,
            "reasoning_type": "fallback",
            "error": str(e)
        }

def detect_out_of_scope(customer_input: str) -> Dict[str, Any]:
    """
    🔍 ກວດສອບວ່າຄຳຖາມນອກເລື່ອງ ຫຼື ບໍ່ມີຂໍ້ມູນໃນ DB ບໍ່
    
    Returns:
        Dict: {
            "is_out_of_scope": bool,
            "reason": str,
            "suggested_action": str
        }
    """
    # 🎯 Call Center Agent Queries - ພະນັກງານຖາມວ່າຈະຕອບລູກຄ້າແນວໃດ
    # ຕົວຢ່າງ: "ລູກຄ້າຖາມວ່າ X, ຈະຕອບແນວໃດດີ?", "ຊ່ວຍຄິດຄຳຕອບໃຫ້ແນ່"
    agent_keywords = [
        "ລູກຄ້າຖາມ", "ລູກຄ້າບອກ", "ລູກຄ້າສົງໄສ", "ລູກຄ້າຢາກຮູ້",
        "ຈະຕອບແນວໃດ", "ຕອບແນວໃດດີ", "ຕອບຢ່າງໄງ", "ຄວນຕອບ",
        "ຊ່ວຍຄິດຄຳຕອບ", "ຊ່ວຍຕອບ", "ໃຫ້ຄຳແນະນຳ", "ແນະນຳວ່າຈະຕອບ",
        "ຜູ້ຊ່ວຍ", "ພະນັກງານ", "agent", "ຊ່ວຍໜ້ອຍ", "ຊ່ວຍຕອບ customer",
        # Thai/English variants
        "ลูกค้าถาม", "ช่วยคิดคำตอบ", "จะตอบยังไง", "ตอบแบบไหนดี",
        "help me answer", "how should I respond", "what should I say"
    ]
    
    is_agent_query = any(keyword in customer_input for keyword in agent_keywords)
    
    if is_agent_query:
        # ຄຳຖາມຈາກພະນັກງານ → ໃຊ້ AI ເພື່ອສ້າງຄຳຕອບທີ່ດີ
        return {
            "is_out_of_scope": False,  # ບໍ່ແມ່ນນອກເລື່ອງ - ເປັນ meta-question
            "reason": "ຄຳຖາມຈາກພະນັກງານ Call Center - ຕ້ອງການຄວາມຊ່ວຍເຫຼືອໃນການຕອບລູກຄ້າ",
            "suggested_action": "use_database_and_ai"  # ໃຊ້ທັງ DB + AI
        }
    
    # Keywords ທີ່ຖືວ່ານອກເລື່ອງ (ບໍ່ກ່ຽວກັບ Telecom)
    # ໝາຍເຫດ: ຕ້ອງໃຊ້ word boundary ເພື່ອປ້ອງກັນ false positive
    # ເຊັ່ນ: "ຢາ" (ຢາພະຍາດ) ບໍ່ຄວນຕອງກັບ "ຢາກ" (ອຍາກ)
    out_of_scope_keywords = [
        "ສູດອາຫານ", "ແຜນທີ່", "ສະພາບອາກາດ", "ຂ່າວ", "ການເມືອງ",
        "ບານເຕະ", "ກິລາ", "ຮູບເງົາ", "ດົນຕີ", "ວັດທະນະທຳ",
        "ປະຫວັດສາດ", "ພູມສາດ", "ຄະນິດສາດ", "ວິທະຍາສາດ",
        "ສຸຂະພາບ", "ແພດ", "ການຮັກສາ", "ໂຣກ",
        # ຄຳສັ້ນໆ ທີ່ອາດຈະເປັນ substring - ເອົາອອກຫຼືໃຊ້ regex
        # "ຢາ" - ເອົາອອກເພາະຈະຕອງກັບ "ຢາກ" (ອຍາກ)
    ]
    
    # ກວດສອບ keywords ທີ່ແນ່ນອນ
    is_out = any(keyword in customer_input for keyword in out_of_scope_keywords)
    
    # ກວດສອບຄຳສັ້ນໆ ດ້ວຍ word boundary (regex)
    # "ຢາ" ຕ້ອງເປັນຄຳທີ່ຢືນຄົນດຽວ ບໍ່ແມ່ນສ່ວນໜຶ່ງຂອງຄຳອື່ນ
    short_keywords_patterns = [
        r'\bຢາ\b',  # ຢາພະຍາດ (ຕ້ອງມີຊ່ອງວ່າງຮອບໆ)
    ]
    for pattern in short_keywords_patterns:
        if re.search(pattern, customer_input):
            is_out = True
            break
    
    if is_out:
        return {
            "is_out_of_scope": True,
            "reason": "ຄຳຖາມນອກເລື່ອງທາງ Telecom",
            "suggested_action": "use_huggingface_directly"
        }
    
    return {
        "is_out_of_scope": False,
        "reason": "ຄຳຖາມກ່ຽວກັບ Telecom",
        "suggested_action": "use_database"
    }


def generate_huggingface_fallback_response(customer_input: str, context: str = "") -> str:
    """
    🤖 ໃຊ້ Hugging Face Model ເຕັມຮູບແບບເມື່ອນອກເລື່ອງ ຫຼື ບໍ່ມີຂໍ້ມູນໃນ DB
    
    Response ຈະປະກອບດ້ວຍ:
    - ຄຳຕອບທີ່ຊັດເຈນ
    - Solution / Troubleshooting Steps (ຖ້າມີ)
    - ຄຳແນະນຳເພີ່ມເຕີມ
    """
    try:
        enhanced_prompt = f"""ທ່ານເປັນຜູ້ຊ່ວຍ AI ທີ່ມີຄວາມສາມາດສູງ ແລະ ຕອບຄຳຖາມໄດ້ທຸກເລື່ອງ.

📝 ຄຳຖາມຈາກລູກຄ້າ: {customer_input}

🎯 ວິທີການຕອບທີ່ດີທີ່ສຸດ:

1️⃣ **ຄຳຕອບຫຼັກ**: ຕອບຄຳຖາມໂດຍກົງ ແລະ ຊັດເຈນ

2️⃣ **ວິທີແກ້ບັນຫາ (Solution)**:
   ✓ ຖ້າເປັນຄຳຖາມກ່ຽວກັບບັນຫາ → ໃຫ້ວິທີແກ້ໄຂຂັ້ນຕອນຕາມຂັ້ນຕອນ
   ✓ ຖ້າລູກຄ້າອາດຈະມີບັນຫາ → ໃຫ້ Troubleshooting Steps ລ່ວງໜ້າ
   
   ຕົວຢ່າງ:
   "ວິທີແກ້ບັນຫາຖ້າພົບ:
   - ຂັ້ນທີ 1: [ວິທີທີ 1]
   - ຂັ້ນທີ 2: [ວິທີທີ 2]
   - ຂັ້ນທີ 3: [ວິທີທີ 3]"

3️⃣ **ຄຳແນະນຳເພີ່ມເຕີມ**: ຂໍ້ມູນທີ່ເປັນປະໂຫຍດເພີ່ມເຕີມ

4️⃣ **ຄຳເຕືອນ/ຂໍ້ຄວນລະວັງ** (ຖ້າຈຳເປັນ): ສິ່ງທີ່ຄວນລະວັງ

📌 ຂໍ້ກຳນົດພິເສດ:
- ໃຊ້ພາສາລາວທີ່ສຸພາບ ແລະ ເປັນມືອາຊີບ
- ຕອບແບບ paragraph (2-4 ວັກ)
- ໃຫ້ solution ທີ່ຊັດເຈນ ແລະ ປະຕິບັດໄດ້ຈິງ
- ຄິດລ່ວງໜ້າວ່າລູກຄ້າອາດຈະເຈີບັນຫາອັນໃດ ແລ້ວໃຫ້ວິທີແກ້ໄຂໄວ້ເລີຍ

ຕອບເປັນພາສາລາວ:"""

        print("   🤖 ໃຊ້ Hugging Face Model Fallback...")
        
        response = client.chat_completion(
            messages=[
                {"role": "system", "content": "ທ່ານເປັນຜູ້ຊ່ວຍ AI ທີ່ຄິດລ່ວງໜ້າ ແລະ ມັກໃຫ້ solution ທີ່ສົມບູນແບບ"},
                {"role": "user", "content": enhanced_prompt}
            ],
            temperature=0.8,  # ເພີ່ມ creativity
            max_tokens=600   # ເພີ່ມເພື່ອໃຫ້ມີພື້ນທີ່ສຳລັບ solution
        )
        
        if response and hasattr(response, 'choices') and len(response.choices) > 0:
            answer = response.choices[0].message.content
            
            # ເພີ່ມ Footer ເຕືອນວ່າເປັນ AI Response
            footer = "\n\n💡 ຫມາຍເຫດ: ຖ້າມີຄຳຖາມກ່ຽວກັບບໍລິການ LTC, ກະລຸນາໂທ 101 ເພື່ອຮັບການຊ່ວຍເຫຼືອຈາກພະນັກງານໂດຍກົງ."
            
            return answer + footer
        else:
            return "ຂໍອະໄພ, ລະບົບບໍ່ສາມາດສ້າງຄຳຕອບໄດ້ໃນຕອນນີ້. ກະລຸນາລອງໃໝ່ ຫຼື ຕິດຕໍ່ພະນັກງານທີ່ 101"
            
    except Exception as e:
        print(f"⚠️ Fallback Error: {e}")
        return f"ຂໍອະໄພ, ເກີດຂໍ້ຜິດພາດໃນການສ້າງຄຳຕອບ. ກະລຸນາຕິດຕໍ່ 101 ເພື່ອຮັບການຊ່ວຍເຫຼືອ."

def suggest_reply_with_gemini(customer_input, conversation_history=""):
    """ໃຊ້ Gemini ວິເຄາະຄຳຖາມ ແລະ ແນະນຳຄຳຕອບອັດສະລິຍະ (Smart Reply) ດ້ວຍ Context ເລິກ"""
    try:
        # 🔍 ຂັ້ນຕອນທີ 0: ກວດສອບວ່ານອກເລື່ອງ ຫຼື ບໍ່
        scope_check = detect_out_of_scope(customer_input)
        
        if scope_check["is_out_of_scope"]:
            print(f"   ⚠️ ຕະຫຼວດພົບ: {scope_check['reason']}")
            print(f"   🔄 ການປະຕິບັດ: {scope_check['suggested_action']}")
            # ໃຊ້ Hugging Face ໂດຍກົງ
            return generate_huggingface_fallback_response(customer_input, conversation_history)
        
        # 0. ກວດສອບກ່ອນວ່າລູກຄ້າຖາມຄຳຖາມທົ່ວໄປ (ບໍ່ກ່ຽວກັບ Cell/Package/ເບີໂທ)
        # ຖ້າເປັນຄຳຖາມທົ່ວໆ ໄປ ເຊັ່ນ: "ເນັດຫມົດໄວບໍ່", "ວິທີປະຢັດເນັດ" ໃຫ້ຕອບດ້ວຍຄວາມຄິດ AI ເທົ່ານັ້ນ
        
        # ກວດສອບກ່ອນວ່າຄຳຖາມມີຂໍ້ມູນສະເພາະບໍ່ (ເບີໂທ/ລາຄາ/Package)
        has_phone_number = bool(re.search(r'20\d{8}|\d{8,10}', customer_input))
        has_price_mention = any(word in customer_input.lower() for word in ["ລາຄາ", "ກີບ", "package", "ແພັກເກັດ"]) or bool(re.search(r'\d{3,}', customer_input))
        has_specific_query = has_phone_number or has_price_mention
        
        # ຖ້າມີຂໍ້ມູນສະເພາະ → ບໍ່ແມ່ນຄຳຖາມທົ່ວໄປ
        # ຕົວຢ່າງ: "ແນະນຳ package 50,000 ກີບ" → has_specific_query=True → is_general_query=False
        general_keywords = ["ຫມົດໄວ", "ປະຢັດ", "ແນວໃດ", "ວິທີ", "ເຮັດແນວໃດ", "ຄືແນວໃດ"]
        has_general_keywords = any(keyword in customer_input for keyword in general_keywords)
        
        # ຄຳຖາມທົ່ວໄປ = ມີ keywords ທົ່ວໆ ໄປ ແຕ່ ບໍ່ມີຂໍ້ມູນສະເພາະ
        is_general_query = has_general_keywords and not has_specific_query
        
        # ດຶງເບີໂທຈາກຄຳຖາມ (ຖ້າມີ)
        phone_match = re.search(r'20\d{8}|\d{8,10}', customer_input)
        phone_number = phone_match.group(0) if phone_match else ""
        
        # ===== ເພີ່ມ: ກວດສອບການໃຊ້ Data (ເນັດຫມົດໄວບໍ່) =====
        data_usage_info = ""
        if phone_number and any(word in customer_input for word in ["ເນັດ", "data", "ຫມົດ", "ໃຊ້"]):
            print(f"   📊 ກຳລັງກວດສອບການໃຊ້ Data ເບີ: {phone_number}")
            usage_data = check_data_usage_pattern(phone_number)
            
            if usage_data.get("found"):
                data_usage_info += f"\n\n📊 ການໃຊ້ເນັດຂອງເບີ {phone_number} (7 ວັນຍ້ອນຫຼັງ):\n"
                data_usage_info += f"   • ປະເພດລູກຄ້າ: {usage_data['usage_level']}\n"
                data_usage_info += f"   • ໃຊ້ທັງໝົດ: {usage_data['total_7days']} (7 ວັນ)\n"
                data_usage_info += f"   • ເຉລີ່ຍຕໍ່ວັນ: {usage_data['avg_daily']}/ວັນ\n"
                data_usage_info += f"   • ສູງສຸດຕໍ່ວັນ: {usage_data['max_daily']}\n"
                data_usage_info += f"   • ຈຳນວນການເຊື່ອມຕໍ່: {usage_data['total_sessions']} ຄັ້ງ\n"
                print(f"   ✓ ພົບຂໍ້ມູນການໃຊ້ Data: ເຊລີ່ຍ {usage_data['avg_daily']}/ວັນ")
        
        # ===== ເພີ່ມ: ກວດສອບປະຫວັດເຕີມເງິນ =====
        refill_info = ""
        if phone_number and any(word in customer_input for word in ["ເຕີມ", "refill", "topup", "ເງິນ"]):
            print(f"   💰 ກຳລັງກວດສອບປະຫວັດເຕີມເງິນ ເບີ: {phone_number}")
            refill_data = check_refill_history(phone_number)
            
            if refill_data.get("found"):
                refill_info += f"\n\n💰 ປະຫວັດເຕີມເງິນຂອງເບີ {phone_number} (30 ວັນຍ້ອນຫຼັງ):\n"
                refill_info += f"   • ເຕີມທັງໝົດ: {refill_data['total_refills']} ຄັ້ງ\n"
                refill_info += f"   • ຍອດລວມ: {refill_data['total_amount']:,} ກີບ\n"
                refill_info += f"   • ເຊລີ່ຍຕໍ່ຄັ້ງ: {refill_data['avg_amount']:,} ກີບ\n"
                refill_info += f"   • ຊ່ອງທາງທີ່ໃຊ້ເຍີະ: {refill_data['most_used_channel']}\n"
                
                # ສະແດງ 3 ຄັ້ງລ່າສຸດ
                if refill_data['refills'][:3]:
                    refill_info += f"\n   📅 ເຕີມລ່າສຸດ:\n"
                    for i, r in enumerate(refill_data['refills'][:3], 1):
                        refill_info += f"      {i}. {r['date']} - {r['amount']:,} ກີບ ({r['channel']})\n"
                
                print(f"   ✓ ພົບປະຫວັດເຕີມເງິນ: {refill_data['total_refills']} ຄັ້ງ")
        
        # ===== ເພີ່ມ: ແນະນຳ Package ທີ່ເໝາະສົມ =====
        recommend_info = ""
        if phone_number and any(word in customer_input for word in ["package", "ແພັກເກັດ", "ແນະນຳ", "ເໝາະສົມ"]):
            print(f"   🎁 ກຳລັງຄົ້ນຫາ Package ທີ່ເໝາະສົມ ເບີ: {phone_number}")
            recommend_data = get_recommended_packages(phone_number)
            
            if recommend_data.get("found"):
                recommend_info += f"\n\n🎁 Package ທີ່ທ່ານມັກໃຊ້:\n"
                for i, pkg in enumerate(recommend_data['favorite_packages'][:3], 1):
                    recommend_info += f"   {i}. {pkg['product_name']} - ໃຊ້ໄປແລ້ວ {pkg['usage_count']} ຄັ້ງ\n"
                recommend_info += f"\n   💡 ແນະນຳ: ທ່ານມັກໃຊ້ Package ປະເພດນີ້ ພວກເຮົາແນະນຳໃຫ້ສືບຕໍ່ໃຊ້ເພື່ອປະຢັດຄ່າໃຊ້ຈ່າຍ"
                print(f"   ✓ ພົບ Package ທີ່ມັກໃຊ້: {len(recommend_data['favorite_packages'])} ປະເພດ")
        
        # ═══════════════════════════════════════════════════════════════════
        # 🚀 UNIVERSAL QUERY ENGINE - ຄົ້ນຫາຂໍ້ມູນຈາກທຸກຕາຕະລາງ
        # ═══════════════════════════════════════════════════════════════════
        universal_query_result = ""
        universal_query_success = False
        
        if UNIVERSAL_ENGINE_ENABLED and universal_executor:
            print("\n" + "="*70)
            print("🚀 Universal Query Engine - ເລີ່ມວິເຄາະຄຳຖາມ...")
            print("="*70)
            
            try:
                # ປະຕິບັດ Universal Query
                uq_result = universal_executor.execute_universal_query(customer_input)
                
                if uq_result.get('success'):
                    universal_query_success = True
                    print(f"\n✅ Universal Query ສຳເລັດ!")
                    print(f"   📊 ຕາຕະລາງທີ່ຖືກ Query: {', '.join(uq_result['tables_queried'])}")
                    print(f"   📈 ຈຳນວນຂໍ້ມູນທີ່ພົບ: {uq_result['row_count']} rows")
                    
                    # ສ້າງຂໍ້ມູນສະຫຼຸບເພື່ອສົ່ງໃຫ້ AI
                    universal_query_result = f"\n\n{'='*70}\n"
                    universal_query_result += f"🌍 UNIVERSAL QUERY RESULTS (ຂໍ້ມູນຈາກທຸກຕາຕະລາງ)\n"
                    universal_query_result += f"{'='*70}\n\n"
                    universal_query_result += uq_result['summary'] + "\n\n"
                    
                    # ເພີ່ມຂໍ້ມູນລະອຽດບາງສ່ວນ (ຈຳກັດເພື່ອປ້ອງກັນ token limit)
                    if uq_result.get('data'):
                        universal_query_result += "📋 ລາຍລະອຽດ (ຈຳກັດ 5 rows):\n"
                        for idx, row in enumerate(uq_result['data'][:5], 1):
                            universal_query_result += f"\n{idx}. "
                            # ສະແດງແຕ່ละ field (ຈຳກັດ 5 fields ທຳອິດ)
                            row_items = list(row.items())[:5]
                            for key, value in row_items:
                                # ຕັດຄ່າທີ່ຍາວເກີນໄປ
                                value_str = str(value)[:100] if value else "N/A"
                                universal_query_result += f"{key}: {value_str}, "
                            universal_query_result += "\n"
                    
                    # ວິເຄາະ Intent
                    analysis = uq_result.get('analysis', {})
                    if analysis:
                        universal_query_result += f"\n💡 ການວິເຄາະຄຳຖາມ:\n"
                        universal_query_result += f"   • ຈຸດປະສົງ: {analysis.get('intent', 'N/A')}\n"
                        universal_query_result += f"   • ປະເພດຄຳຖາມ: {analysis.get('query_type', 'N/A')}\n"
                        universal_query_result += f"   • ຄວາມເຊື່ອໝັ້ນ: {analysis.get('confidence', 0):.1%}\n"
                    
                    universal_query_result += f"\n{'='*70}\n"
                    
                else:
                    print(f"\n⚠️  Universal Query ບໍ່ພົບຂໍ້ມູນ")
                    if uq_result.get('message'):
                        print(f"   ເຫດຜົນ: {uq_result['message']}")
                    
            except Exception as e:
                print(f"\n❌ Universal Query ເກີດຂໍ້ຜິດພາດ: {str(e)}")
                import traceback
                traceback.print_exc()
        
        # 1. ກວດສອບວ່າລູກຄ້າຖາມກ່ຽວກັບຄວາມໄວເນັດບໍ່
        network_query = detect_network_speed_query(customer_input)
        network_info = ""
        
        if network_query.get("is_network_query", False) and not is_general_query:
            phone_number = network_query.get("phone_number", "")
            if phone_number:
                print(f"   📶 ກຳລັງກວດສອບເນັດເບີ: {phone_number}")
                speed_data = check_network_speed(phone_number)
                
                if speed_data.get("found"):
                    network_info += f"\n\n📶 ຂໍ້ມູນການໃຊ້ງານເນັດຂອງເບີ {phone_number} (ລ່າສຸດ):\n"
                    network_info += f"   📊 ພົບຂໍ້ມູນທັງໝົດ: {speed_data['total_records']} ລາຍການ\n\n"
                    
                    # ຊ່ວງເວລາທີ່ໃຊ້ງານຫຼາຍທີ່ສຸດ
                    if speed_data['peak_hours']:
                        network_info += "   ⏰ ຊ່ວງທີ່ມີການໃຊ້ງານຫຼາຍທີ່ສຸດ:\n"
                        for i, peak in enumerate(speed_data['peak_hours'], 1):
                            network_info += f"      {i}. {peak['time']} - {peak['usage_count']} ຄັ້ງ\n"
                    
                    # Cell ທີ່ໃຊ້ງານຫຼາຍທີ່ສຸດ
                    if speed_data['top_cells']:
                        network_info += "\n   📡 Cell ທີ່ທ່ານໃຊ້ງານເປັນປົກກະຕິ:\n"
                        for i, cell in enumerate(speed_data['top_cells'], 1):
                            network_info += f"      {i}. {cell['cell']}\n"
                            network_info += f"         • ການໃຊ້ງານ: {cell['usage_count']} ຄັ້ງ\n"
                            network_info += f"         • ພື້ນທີ່: {cell['province']}, {cell['district']}, {cell['village']}\n"
                            network_info += f"         • ເຄືອຂ່າຍ: {cell['network']}\n"
                    
                    # ຕຳແໜ່ງປັດຈຸບັນ
                    if speed_data['latest_location']:
                        loc = speed_data['latest_location']
                        network_info += f"\n   📍 ຕຳແໜ່ງປັດຈຸບັນ:\n"
                        network_info += f"      • Cell: {loc['cell_name']} ({loc['cellid']})\n"
                        network_info += f"      • ພື້ນທີ່: {loc['province']}, {loc['district']}, {loc['village']}\n"
                        network_info += f"      • ເຄືອຂ່າຍ: {loc['network']}\n"
                    
                    # ເພີ່ມ: ແນະນຳ Cell ໃກ້ຄຽງທີ່ວ່າງກວ່າ
                    if speed_data.get('nearby_cells') and len(speed_data['nearby_cells']) > 0:
                        network_info += f"\n   💡 ແນະນຳ Cell ໃກ້ຄຽງທີ່ມີຄວາມໄວດີກວ່າ:\n"
                        for i, cell in enumerate(speed_data['nearby_cells'][:3], 1):  # ສະແດງສູງສຸດ 3 Cell
                            network_info += f"      {i}. {cell['cell_name']}\n"
                            network_info += f"         • ຄົນໃຊ້ງານ: {cell['user_count']} ເບີ (ຫນ້ອຍກວ່າ {100 - cell['congestion_ratio']:.0f}%)\n"
                            network_info += f"         • ພື້ນທີ່: {cell['village']}, {cell['district']}, {cell['province']}\n"
                        print(f"   ✓ ພົບ Cell ໃກ້ຄຽງ: {len(speed_data['nearby_cells'])} Cell")
                    else:
                        print(f"   ⚠️  ບໍ່ພົບ Cell ໃກ້ຄຽງທີ່ວ່າງກວ່າໃນເຂດນີ້")
                    
                    print(f"   ✓ ພົບຂໍ້ມູນເນັດ: {speed_data['total_records']} ລາຍການ")
                else:
                    network_info += f"\n\n📶 ບໍ່ພົບຂໍ້ມູນການໃຊ້ງານເນັດຂອງເບີ {phone_number}"
        
        # 2. ກວດສອບວ່າລູກຄ້າຖາມກ່ຽວກັບເບີໂທບໍ່
        phone_query = detect_phone_query(customer_input)
        phone_info = ""
        
        if phone_query.get("is_phone_query", False):
            phone_number = phone_query.get("phone_number", "")
            query_type = phone_query.get("query_type", "both")
            
            print(f"   📞 ກຳລັງກວດສອບເບີ: {phone_number}")
            
            if query_type in ["history", "both"]:
                # ກວດປະຫວັດການໂທເຂົ້າ Call Center (ຈາກຕາຕະລາງ callcenter_data)
                history = check_phone_history(phone_number)
                if history:
                    total_count = len(history)
                    limited_history = history[:5]  # ສະແດງ 5 ລາຍການແຮກ
                    print(f"   ✓ ພົບປະຫວັດການໂທ Call Center {total_count} ຄັ້ງ (ສະແດງ {len(limited_history)} ລາຍການ)")
                    
                    phone_info += f"\n\n📞 ປະຫວັດການໂທເຂົ້າ Call Center ຂອງເບີ {phone_number}:\n"
                    phone_info += f"   ພົບທັງໝົດ: {total_count} ຄັ້ງ\n\n"
                    phone_info += "   ລາຍລະອຽດ:\n"
                    phone_info += "\n".join([f"   {item}" for item in limited_history])
                    
                    if total_count > 5:
                        phone_info += f"\n   ... (ອີກ {total_count - 5} ລາຍການ)"
                else:
                    print(f"   ⚠️ ບໍ່ພົບປະຫວັດການໂທເຂົ້າ Call Center")
                    phone_info += f"\n\n📞 ເບີ {phone_number}: ບໍ່ມີປະຫວັດການໂທເຂົ້າ Call Center ໃນລະບົບ"
            
            if query_type in ["location", "both"]:
                # ກວດທີ່ຢູ່
                location = check_phone_location(phone_number)
                if location:
                    print(f"   ✓ ພົບທີ່ຢູ່: {location['province']}/{location['district']}")
                    phone_info += f"\n\n📍 ທີ່ຢູ່ຂອງເບີ {phone_number}:\n"
                    phone_info += f"   • ແຂວງ: {location['province']}\n"
                    phone_info += f"   • ເມືອງ: {location['district']}\n"
                    phone_info += f"   • ບ້ານ: {location['village']}\n"
                    phone_info += f"   (ຂໍ້ມູນທີ່ປາກົດຫຼາຍທີ່ສຸດ: {location['frequency']} ຄັ້ງ)"
                else:
                    phone_info += f"\n\n📍 ເບີ {phone_number}: ບໍ່ມີຂໍ້ມູນທີ່ຢູ່ໃນລະບົບ"
        
        # 3. ກວດສອບວ່າລູກຄ້າຕ້ອງການຖາມກ່ຽວກັບລາຄາ Package ບໍ່
        price_query = detect_price_query(customer_input)
        package_info = ""
        
        if price_query.get("is_price_query", False):
            print("   🔍 ກຳລັງຄົ້ນຫາ Package ຈາກ Database...")
            
            query_type = price_query.get("query_type", "all")
            packages = []
            
            if query_type == "exact" and price_query.get("price"):
                # ຄົ້ນຫາລາຄາແບບຕົງກັນ
                exact_price = price_query.get("price")
                packages = search_packages_by_price(exact_price=exact_price)
                print(f"   ✓ ພົບ {len(packages)} Package ລາຄາ {exact_price} ກີບ")
                
            elif query_type == "range" and price_query.get("price_range"):
                # ຄົ້ນຫາແບບຊ່ວງລາຄາ
                price_range = price_query.get("price_range")
                packages = search_packages_by_price(price_range=price_range)
                print(f"   ✓ ພົບ {len(packages)} Package ໃນຊ່ວງ {price_range[0]}-{price_range[1]} ກີບ")
                
            else:
                # ສະແດງ Package (ຈຳກັດ Top 5 ເພື່ອປ້ອງກັນ token limit)
                packages = search_packages_by_price()[:5]
                print(f"   ✓ ພົບ {len(packages)} Package (ສະແດງ 5 ລາຍການແຮກ)")
            
            # ສ້າງຂໍ້ມູນ Package ເພື່ອສົ່ງໃຫ້ AI (ຫຍໍ້ໃຫ້ສັ້ນ)
            if packages:
                # ຈຳກັດສູງສຸດ 5 packages
                limited_packages = packages[:5]
                
                # ຈັດກຸ່ມແພັກເກັດຕາມລາຄາ
                packages_by_price = {}
                for pkg in limited_packages:
                    price = pkg['price']
                    if price not in packages_by_price:
                        packages_by_price[price] = []
                    packages_by_price[price].append(pkg)
                
                # ສ້າງລາຍການທີ່ຈັດກຸ່ມແລ້ວ (ສັ້ນ)
                package_list = []
                package_list.append(f"📦 Package ({len(limited_packages)} Package):")
                
                # ສະແດງແຕ່ລະກຸ່ມລາຄາ (ຕັດຊື່ໃຫ້ສັ້ນເພື່ອປະຫຍັດ tokens)
                for price in sorted(packages_by_price.keys()):
                    pkgs = packages_by_price[price]
                    package_list.append(f"ລາຄາ {int(price):,} ກີບ:")
                    for pkg in pkgs:
                        # ຕັດຊື່ package ສູງສຸດ 60 ຕົວອັກສອນ
                        short_name = pkg['name'][:60] + "..." if len(pkg['name']) > 60 else pkg['name']
                        # ສ້າງຄຳອະທິບາຍສັ້ນໆສຳລັບແຕ່ລະ package
                        desc_parts = []
                        if pkg.get('volume_mb'):
                            try:
                                vol = int(pkg['volume_mb'])
                                desc_parts.append(f"Data: {vol:,} MB")
                            except:
                                desc_parts.append(f"Data: {pkg['volume_mb']}")
                        if pkg.get('type'):
                            desc_parts.append(f"ປະເພດ: {pkg['type']}")
                        if pkg.get('offer'):
                            # ຕັດອອກໃຫ້ສັ້ນເພື່ອອ່ານງ່າຍ
                            offer_short = pkg['offer'][:80] + "..." if len(str(pkg['offer'])) > 80 else pkg['offer']
                            desc_parts.append(f"ໂປຣໂມຊັ່ນ: {offer_short}")
                        description_line = "; ".join([str(p) for p in desc_parts]) if desc_parts else ""
                        package_list.append(f"  • {short_name}")
                        if description_line:
                            package_list.append(f"     – {description_line}")
                
                package_info = "\n" + "\n".join(package_list)
            else:
                package_info = "\n\n⚠️ ບໍ່ພົບ Package ທີ່ຟົງກັບເງື່ອນໄຂ"
        
        # 4. ຄົ້ນຫາບັນຫາທີ່ຄ້າຍຄືກັນຈາກ Call Center Database (🔥 ສຳຄັນ!)
        print("   🔍 ກຳລັງຄົ້ນຫາບັນຫາທີ່ຄ້າຍຄືກັນຈາກ Call Center...")
        similar_complaints = search_similar_complaints(customer_input, limit=3)
        complaint_info = ""
        
        if similar_complaints:
            print(f"   ✓ ພົບບັນຫາທີ່ຄ້າຍຄືກັນ {len(similar_complaints)} ລາຍການ")
            complaint_info = "\n\n🎯 ບັນຫາທີ່ຄ້າຍຄືກັນຈາກລູກຄ້າຄົນອື່ນ:\n"
            for i, complaint in enumerate(similar_complaints, 1):
                complaint_info += f"\n{i}. ປະເພດ: {complaint['classification']}\n"
                # ຫຍໍ້ຄຳອະທິບາຍໃຫ້ສັ້ນ
                desc_short = complaint['description'][:100] + "..." if len(str(complaint['description'])) > 100 else complaint['description']
                complaint_info += f"   ລາຍລະອຽດ: {desc_short}\n"
                
                # ສາເຫດ (root_cause)
                if complaint['root_cause']:
                    root_cause_short = complaint['root_cause'][:150] + "..." if len(str(complaint['root_cause'])) > 150 else complaint['root_cause']
                    complaint_info += f"   ສາເຫດ: {root_cause_short}\n"
                
                # ວິທີແກ້ (solution) - ສຳຄັນທີ່ສຸດ!
                if complaint['solution']:
                    solution_short = complaint['solution'][:200] + "..." if len(str(complaint['solution'])) > 200 else complaint['solution']
                    complaint_info += f"   ✅ ວິທີແກ້: {solution_short}\n"
        else:
            print("   ⚠️ ບໍ່ພົບບັນຫາທີ່ຄ້າຍຄືກັນ")
        
        # 5. ຄົ້ນຫາວິທີແກ້ໄຂທີ່ກ່ຽວຂ້ອງ (Semantic Search)
        relevant_solutions = find_relevant_solutions(customer_input, company_manual)
        
        # 🔍 ກວດສອບວ່າມີຂໍ້ມູນໃນ DB ບໍ່
        has_db_data = bool(
            network_info or 
            phone_info or 
            (package_info and "⚠️ ບໍ່ພົບ" not in package_info) or
            data_usage_info or
            refill_info or
            recommend_info or
            relevant_solutions or
            complaint_info or  # ✨ ເພີ່ມ complaint info
            universal_query_success  # ✨ Universal Query ພົບຂໍ້ມູນ
        )
        
        # ຖ້າບໍ່ມີຂໍ້ມູນເລີຍໃນ DB → ໃຊ້ Hugging Face Fallback
        if not has_db_data:
            print("   ⚠️ ບໍ່ມີຂໍ້ມູນກ່ຽວຂ້ອງໃນ Database")
            print("   🔄 Redirect → Hugging Face Model Fallback")
            return generate_huggingface_fallback_response(customer_input, conversation_history)
        
        # 6. ສ້າງ Context ຈາກວິທີແກ້ໄຂທີ່ພົບ (ຈຳກັດຄວາມຍາວເພື່ອປ້ອງກັນ token limit)
        if relevant_solutions:
            # ຈຳກັດແຕ່ລະ solution ໃຫ້ສັ້ນ (100 chars ເທົ່ານັ້ນ)
            manual_context = "\n".join([sol[:100] + "..." if len(sol) > 100 else sol for sol in relevant_solutions[:2]])
            context_note = "ພົບວິທີແກ້ໄຂ"
        else:
            # ຖ້າບໍ່ພົບ, ໃຊ້ບາງສ່ວນ (ຈຳກັດ 3 items ສູງສຸດ, ແຕ່ລະ item 60 chars)
            manual_context = "\n".join([f"{k[:30]}: {v[:60]}" for k, v in list(company_manual.items())[:3]])
            context_note = "ບໍ່ພົບວິທີແກ້ໄຂກົງກັນ"
        
        # 7. ສ້າງ Few-shot Examples (ຕັວຢ່າງການຕອບທີ່ດີ - ເພີ່ມຕົວຢ່າງປະຫວັດ Call Center)
        few_shot_examples = """
ຕົວຢ່າງການຕອບ:

1. ລູກຄ້າ: "ອິນເຕີເນັດບໍ່ໄດ້"
   AI: "ຂໍອະໄພທີ່ທ່ານພົບບັນຫາ. ກະລຸນາລອງປິດ-ເປີດ Modem ໃໝ່, ກວດສາຍເຊື່ອມຕໍ່. ຖ້າບໍ່ໄດ້ພວກເຮົາສົ່ງຊ່າງພາຍໃນ 24 ຊົ່ວໂມງ"

2. ລູກຄ້າ: "ເນັດຊ້າຫຼາຍ"
   AI: "ເຂົ້າໃຈຄວາມຮູ້ສຶກຂອງທ່ານ. ສາເຫດອາດເປັນຊົ່ວໂມງນຳໃຊ້ສູງ, ພວກເຮົາຈະ reconfig ລະບົບໃຫ້. ລອງໃໝ່ພາຍໃນ 5-10 ນາທີ"

3. ລູກຄ້າ: "ເບີ 2055401214 ເນັດຊ້າກວດໃຫ້"
   AI: "ຈາກການກວດສອບ ທ່ານຢູ່ Cell VTE_PHONTHONG_L18 ມີຄົນໃຊ້ 42 ເບີ ເຮັດໃຫ້ຊ້າໃນຊ່ວງບ່າຍ 14:00. ແນະນຳເຄື່ອນຍ້າຍໄປ Cell VTE_PHONTHONG_MARKET_L21 ທີ່ມີຄົນໃຊ້ພຽງ 8 ເບີ (ວ່າງກວ່າ 68%)"

4. ລູກຄ້າ: "ເບີ 2055401214 ເຄີຍໂທເຂົ້າມາ Call Center ບໍ່?"
   AI: "ຈາກການກວດສອບລະບົບ, ພົບວ່າເບີນີ້ເຄີຍຕິດຕໍ່ Call Center ມາແລ້ວທັງໝົດ 3 ຄັ້ງ:
   
   📞 ຄັ້ງທີ່ 1: 15/01/2024, 10:30 - ບັນຫາ: ເນັດຊ້າ → ສະຖານະ: ແກ້ໄຂສຳເລັດ
   📞 ຄັ້ງທີ່ 2: 20/01/2024, 14:15 - ບັນຫາ: ບໍ່ສາມາດໂທອອກໄດ້ → ສະຖານະ: ແກ້ໄຂສຳເລັດ
   📞 ຄັ້ງທີ່ 3: 28/01/2024, 09:00 - ບັນຫາ: ຕ້ອງການສອບຖາມແພັກເກັດ → ສະຖານະ: ແກ້ໄຂສຳເລັດ
   
   ວິເຄາະ: ເບີນີ້ເຄີຍພົບບັນຫາຫຼັກແມ່ນເລື່ອງຄວາມໄວເນັດ ແລະ ສັນຍານ. ຖ້າມີບັນຫາຄືນອີກ ແນະນຳລອງເຄື່ອນຍ້າຍໄປ Cell ທີ່ມີສັນຍານດີກວ່າ ຫຼື ໂທມາ 101 ເພື່ອລາຍງານບັນຫາໃໝ່ນະຄະ"
"""
        
        # 4. ສ້າງ Prompt ທີ່ມີ Context ເລິກ
        # ສ້າງຄຳແນະນຳພິເສດ
        special_instructions = []
        
        if package_info:
            special_instructions.append(f"""
🚨🚨🚨 ບັງຄັບສູງສຸດ - ຫ້າມລະເມີດ: ລູກຄ້າຖາມກ່ຽວກັບ Package ຈາກ DATABASE! 🚨🚨🚨

📋 **ກົດບັງຄັບ (ຕ້ອງປະຕິບັດທຸກຢ່າງ):**

❌ **ຫ້າມຢ່າງເດັດຂາດ:**
   • ຫ້າມສ້າງລາຍການ Package ປອມ/ສົມມຸດຕິຂຶ້ນມາເອງ
   • ຫ້າມໃຊ້ຄຳວ່າ "ເເພັກເກັດນີ້ປະກອບດ້ວຍ" ຖ້າບໍ່ມີຂໍ້ມູນຈິງ
   • ຫ້າມແຕ່ງ Data/Vol_MB/ລາຄາທີ່ບໍ່ມີໃນ Database
   • ຫ້າມເວົ້າ "ໂທຟຣີ X ນາທີ" ຖ້າບໍ່ມີໃນຂໍ້ມູນ

✅ **ຕ້ອງເຮັດ (ບັງຄັບ):**
   1. **ຄັດລອກຊື່ Package ຈາກລຸ່ມນີ້ທຸກຕົວ** ທີ່ລະບົບພົບໃນ Database:
{package_info}

   2. **ສະແດງທຸກລາຍການຂ້າງເທິງ** ຢ່າງຄົບຖ້ວນ ດ້ວຍໂຄງສ້າງ:
      • ຊື່ Package (ນຳມາຈາກລຸ່ມນີ້)
      • ລາຄາ (ຕາມທີ່ລະບຸ)
      • Data/Vol_MB (ຖ້າມີໃນຂໍ້ມູນ)
      • ປະເພດ/Type (ຖ້າມີ)
      • ໂປຣໂມຊັ່ນ (ຖ້າມີ product_offer)

   3. **ອະທິບາຍເຕີມຢ່າງມືອາຊີບ:**
      - ອະທິບາຍຄວາມເໝາະສົມຂອງແຕ່ລະ package
      - ເປຼຽບທຽບຄວາມແຕກຕ່າງລະຫວ່າງ package
      - ແນະນຳ package ທີ່ເໝາະກັບລູກຄ້າຫຼາຍທີ່ສຸດ

   4. **ຖ້າລະບົບບໍ່ພົບ Package ໃດໆ** (ເຫັນ "⚠️ ບໍ່ພົບ Package"):
      → ບອກຄວາມຈິງວ່າ "ຂໍອະໄພ ລະບົບບໍ່ພົບ Package ໃນລາຄານີ້ໃນ Database"
      → ຖາມລູກຄ້າວ່າຕ້ອງການລາຄາອື່ນບໍ່
      → ຫ້າມສ້າງ Package ປອມຂຶ້ນມາ

📌 **ໂຄງສ້າງການຕອບທີ່ຖືກຕ້ອງ:**
Paragraph 1: ບອກລູກຄ້າວ່າພົບ X Package ໃນລາຄາ Y ກີບ
Paragraph 2-3: ລະບຸລາຍການທຸກ Package ພ້ອມລາຍລະອຽດຈາກ Database
Paragraph 4: ເປຼຽບທຽບ ແລະ ແນະນຳ package ທີ່ດີທີ່ສຸດ

⚠️ ຈື່ໄວ້: ຂໍ້ມູນທຸກຢ່າງຕ້ອງມາຈາກ package_info ຂ້າງເທິງເທົ່ານັ້ນ!
""")
        
        if phone_info:
            special_instructions.append("""
⚠️ ສຳຄັນຫຼາຍ: ລູກຄ້າຖາມກ່ຽວກັບເບີໂທ/ປະຫວັດ Call Center!

📞 **ກໍລະນີຖາມປະຫວັດ Call Center (ເຊັ່ນ: "ເບີນີ້ເຄີຍໂທເຂົ້າມາບໍ່?", "ມີປະຫວັດຮ້ອງທຸກບໍ່?"):**
   ✓ **ທ່ານຕ້ອງສະແດງປະຫວັດການໂທເຂົ້າ Call Center ທັງໝົດ** ທີ່ລະບົບຄົ້ນພົບ
   ✓ **ບອກຈຳນວນທັງໝົດ** ແລະ **ລາຍລະອຽດຂອງແຕ່ລະຄັ້ງ** (ວັນທີ່, ເວລາ, ບັນຫາ, ຜົນການແກ້ໄຂ)
   ✓ **ວິເຄາະແນວໂນ້ມບັນຫາ** ທີ່ເບີນີ້ເຄີຍພົບເລື້ອຍໆ
   ✓ ຖ້າ**ບໍ່ມີປະຫວັດ** → ບອກຢ່າງຊັດເຈນວ່າ "ຈາກການກວດສອບລະບົບ, ເບີນີ້ບໍ່ມີປະຫວັດການຕິດຕໍ່ Call Center ມາກ່ອນ"
   
📍 **ກໍລະນີຖາມທີ່ຢູ່/ທີ່ຕັ້ງ:**
   ✓ ສະແດງທີ່ຢູ່ທີ່ລົງທະບຽນ (ບ້ານ, ເມືອງ, ແຂວງ)
   ✓ ບອກວ່າຂໍ້ມູນນີ້ຖືກຕ້ອງຕາມລະບົບ
   
🔧 **ກໍລະນີຖາມບັນຫາທີ່ເຄີຍແກ້ໄຂ:**
   ✓ ສະຫຼຸບບັນຫາທີ່ເຄີຍພົບຫຼາຍທີ່ສຸດ
   ✓ ສະແດງວິທີການແກ້ໄຂທີ່ເຄີຍໃຊ້ໃນອະດີດ
   ✓ ແນະນຳການປ້ອງກັນບັນຫາເຫຼົ່ານັ້ນບໍ່ໃຫ້ເກີດຂຶ້ນອີກ
""")
        
        if complaint_info:
            special_instructions.append("""
🚨🚨🚨 ສຳຄັນທີ່ສຸດ: ລະບົບພົບບັນຫາທີ່ຄ້າຍຄືກັນຈາກ Call Center Database! 🚨🚨🚨

📋 **ກົດບັງຄັບການໃຊ້ຂໍ້ມູນ Complaints (ຕ້ອງປະຕິບັດທຸກຢ່າງ):**

✅ **ຕ້ອງເຮັດ (ບັງຄັບ):**
   1. **ວິເຄາະບັນຫາທີ່ຄ້າຍຄືກັນ:**
      • ລະບົບພົບວ່າມີລູກຄ້າຄົນອື່ນເຄີຍພົບບັນຫາທີ່ຄ້າຍຄືກັນ
      • ແຈ້ງລູກຄ້າວ່າບັນຫານີ້ເຄີຍມີການແກ້ໄຂມາແລ້ວ
      • ສ້າງຄວາມໝັ້ນໃຈວ່າພວກເຮົາມີປະສົບການໃນການແກ້ໄຂບັນຫານີ້

   2. **ນຳວິທີແກ້ໄຂທີ່ເຄີຍໃຊ້ງານສຳເລັດມາແນະນຳ:**
      • ອ້າງອີງວິທີແກ້ໄຂຈາກ solution ແລະ root_cause ທີ່ມີໃນຂໍ້ມູນ
      • ຖ້າມີທັງ solution ແລະ root_cause, ໃຫ້ສຳຄັນກັບ solution ເປັນພິເສດ
      • ອະທິບາຍວິທີການແກ້ໄຂໃຫ້ລູກຄ້າເຂົ້າໃຈງ່າຍ
      • ບອກຂັ້ນຕອນການແກ້ໄຂຢ່າງຊັດເຈນ

   3. **ສ້າງຄຳຕອບແບບມືອາຊີບ:**
      • ເລີ່ມດ້ວຍການເຫັນອົກເຫັນໃຈ: "ຂໍອະໄພທີ່ທ່ານພົບບັນຫານີ້"
      • ບອກວ່າບັນຫານີ້ເຄີຍມີລູກຄ້າຄົນອື່ນພົບເຊັ່ນກັນ
      • ແນະນຳວິທີແກ້ໄຂຕາມຂໍ້ມູນຈາກ Database
      • ໃຫ້ທາງເລືອກເພີ່ມເຕີມຖ້າວິທີທຳອິດບໍ່ສຳເລັດ

   4. **ໂຄງສ້າງການຕອບທີ່ດີ:**
      Paragraph 1: ເຫັນອົກເຫັນໃຈ + ບອກວ່າເຄີຍມີກໍລະນີຄ້າຍຄືກັນ
      Paragraph 2: ອະທິບາຍສາເຫດຂອງບັນຫາ (ຈາກ root_cause ຖ້າມີ)
      Paragraph 3: ແນະນຳວິທີແກ້ໄຂຈາກ solution ຢ່າງລະອຽດ (ບັງຄັບຕ້ອງມີ!)
      Paragraph 4: ທາງເລືອກເພີ່ມເຕີມ + ຕິດຕໍ່ 101 ຖ້າບໍ່ສຳເລັດ

❌ **ຫ້າມເຮັດ:**
   • ຫ້າມເວົ້າວ່າ "ລູກຄ້າຄົນອື່ນ" ໂດຍບໍ່ມີຂໍ້ມູນ complaint_info
   • ຫ້າມສ້າງວິທີແກ້ໄຂປອມຂຶ້ນມາຖ້າບໍ່ມີໃນ solution ຫຼື root_cause
   • ຫ້າມບອກລາຍລະອຽດເບີໂທຫຼືຂໍ້ມູນສ່ວນຕົວຂອງລູກຄ້າຄົນອື່ນ
   • ຫ້າມໃຊ້ຄຳວ່າ "ຈາກ callcenter_data" ຫຼື "ຈາກ database"

📌 **ຕົວຢ່າງການຕອບທີ່ດີ:**
"ຂໍອະໄພທີ່ທ່ານພົບບັນຫາກ່ຽວກັບການເຊື່ອມຕໍ່ອິນເຕີເນັດ. ຈາກປະສົບການຂອງພວກເຮົາ, ບັນຫານີ້ເຄີຍມີລູກຄ້າຫຼາຍທ່ານພົບເຊັ່ນກັນ ແລະ ໄດ້ຮັບການແກ້ໄຂສຳເລັດແລ້ວ.

ສາເຫດຫຼັກມັກມາຈາກການຕັ້ງຄ່າ APN ທີ່ບໍ່ຖືກຕ້ອງ. ພວກເຮົາແນະນຳວິທີແກ້ໄຂດັ່ງນີ້:
1. ເຂົ້າໄປທີ່ Settings > Mobile Network > Access Point Names
2. ກົດເພີ່ມ APN ໃໝ່ດ້ວຍຄ່າ: Name=LTC Internet, APN=ltcinternet
3. ບັນທຶກ ແລະ ເລືອກ APN ທີ່ສ້າງໃໝ່
4. Restart ໂທລະສັບ

ຖ້າວິທີນີ້ບໍ່ສຳເລັດ, ກະລຸນາຕິດຕໍ່ 101 ເພື່ອໃຫ້ທີມງານຊ່ວຍກວດສອບລະອຽດເພີ່ມເຕີມນະຄະ."

⚠️ ຈື່ໄວ້: ໃຊ້ຂໍ້ມູນທີ່ຢູ່ໃນ complaint_info (ທັງ solution ແລະ root_cause) ບໍ່ແມ່ນຕົວຢ່າງຂ້າງເທິງ!
""")
        
        if network_info:
            special_instructions.append("""
🚨🚨🚨 ບັງຄັບ - ຕ້ອງປະຕິບັດ 100%: ລູກຄ້າຖາມກ່ຽວກັບຄວາມໄວເນັດ/Cell! 🚨🚨🚨

📋 **ຂໍ້ກຳນົດການຕອບ (ບັງຄັບທຸກຢ່າງ):**

1️⃣ **ບອກ Cell ປັດຈຸບັນ + ສະຖິຕິ (ບັງຄັບ):**
   - ຕ້ອງບອກຊື່ Cell ທີ່ລູກຄ້າໃຊ້ງານຢ່າງຊັດເຈນ (ເຊັ່ນ: "VTE_PHONTHONG_L18")
   - ຕ້ອງບອກຈຳນວນຄົນໃຊ້ງານໃນ Cell ນັ້ນ (ເຊັ່ນ: "42 ເບີ")
   - ວິເຄາະວ່າເປັນສາເຫດຂອງຄວາມຊ້າ

2️⃣ **ແນະນຳ Cell ໃກ້ຄຽງ (ບັງຄັບຖ້າມີຂໍ້ມູນ "💡 ແນະນຳ Cell"):**
   ⚠️ ຖ້າເຫັນ "💡 ແນະນຳ Cell ໃກ້ຄຽງ" ໃນ network_info:
   
   ✅ ຕ້ອງເຮັດທຸກຢ່າງນີ້:
   • ບອກຊື່ Cell ທີ່ແນະນຳຢ່າງຊັດເຈນ (ເຊັ່ນ: "VTE_PHONTHONG_MARKET_L21_2")
   • ບອກຈຳນວນຄົນໃຊ້ງານ (ເຊັ່ນ: "8 ເບີ")
   • ບອກທີ່ຕັ້ງ (ເຊັ່ນ: "ບ້ານຕາດຫຼວງ ເມືອງໄຊເສດຖາ")
   • ບອກຄວາມແຕກຕ່າງ (ເຊັ່ນ: "ວ່າງກວ່າ 68%")
   • ແນະນຳໃຫ້ເຄື່ອນຍ້າຍໄປຫາ Cell ນັ້ນ
   
   ❌ ຫ້າມເຮັດ:
   • ຫ້າມໃຊ້ "[ຊື່ Cell]" ຫຼື "[ທີ່ຕັ້ງ]"
   • ຫ້າມເວົ້າວ່າ "ບໍ່ມີຂໍ້ມູນ" ຖ້າເຫັນ "💡 ແນະນຳ Cell"
   • ຫ້າມຂ້າມສ່ວນນີ້

3️⃣ **ໂຄງສ້າງການຕອບແບບສົມບູນ:**
   Paragraph 1: ວິເຄາະສະຖານະການ + Cell ປັດຈຸບັນ + ຈຳນວນຄົນໃຊ້
   Paragraph 2: ແນະນຳ Cell ໃກ້ຄຽງທີ່ດີກວ່າ (ຖ້າມີ) + ລາຍລະອຽດທີ່ຕັ້ງ
   Paragraph 3: ວິທີແກ້ໄຂເພີ່ມເຕີມ + ຕິດຕໍ່ 101

📌 **ຕົວຢ່າງການຕອບທີ່ຖືກຕ້ອງ 100%:**
"ຈາກການກວດສອບເບີ 2055401214, ພວກເຮົາພົບວ່າທ່ານກຳລັງໃຊ້ງານຢູ່ Cell VTE_PHONTHONG_L18 ເຊິ່ງປັດຈຸບັນມີຜູ້ໃຊ້ງານ 42 ເບີ. ນີ້ເປັນສາເຫດທີ່ເຮັດໃຫ້ເນັດຂອງທ່ານຊ້າໃນຊ່ວງເວລາ peak ໂດຍສະເພາະບ່າຍ 14:00-16:00.

ພວກເຮົາແນະນຳໃຫ້ທ່ານລອງເຄື່ອນຍ້າຍໄປຫາ Cell VTE_PHONTHONG_MARKET_L21 ທີ່ຕັ້ງຢູ່ບ້ານຕາດຫຼວງ ເມືອງໄຊເສດຖາ ເຊິ່ງປັດຈຸບັນມີຄົນໃຊ້ງານພຽງ 8 ເບີເທົ່ານັ້ນ (ວ່າງກວ່າ 68%) ຈະເຮັດໃຫ້ເນັດໄວຂຶ້ນຫຼາຍ.

ນອກຈາກນີ້, ທ່ານສາມາດລອງປິດ-ເປີດໂທລະສັບໃໝ່ ຫຼື ຕິດຕໍ່ 101 ເພື່ອໃຫ້ພະນັກງານຊ່ວຍ reconfig ລະບົບ."

⚠️ ຈື່ໄວ້: ຕ້ອງໃຊ້ຂໍ້ມູນຈິງທີ່ຢູ່ໃນ network_info ບໍ່ແມ່ນຕົວຢ່າງຂ້າງເທິງ!
""")
        
        # ═══ 🌟 RAG ENHANCEMENT - ເພີ່ມຄວາມສາມາດ RAG (ປັບປຸງໃໝ່) ═══
        rag_context = ""
        rag_instructions = ""
        rag_data_available = False
        
        if RAG_ENABLED and rag_orchestrator:
            try:
                print("   🤖 ກຳລັງໃຊ້ RAG System ວິເຄາະຄຳຖາມ...")
                rag_result = rag_orchestrator.process_question(customer_input)
                
                if rag_result['confidence'] > 0.3:  # ເອົາທີ່ໜ້າເຊື່ອຖືຫຼາຍກວ່າ 30%
                    # ສ້າງ Context ຈາກ Schema
                    rag_context = f"\n\n{'='*60}\n🧠 RAG SYSTEM - ຂໍ້ມູນ Schema ທີ່ກ່ຽວຂ້ອງ:\n{'='*60}\n"
                    rag_context += rag_result['context'][:1500]  # ເພີ່ມຂຶ້ນເປັນ 1500 ຕົວອັກສອນ
                    
                    # ສ້າງຄຳແນະນຳສຳລັບ AI
                    relevant_table_names = [f"{t.database}.{t.table_name}" for t in rag_result['relevant_tables']]
                    rag_instructions = f"""

🔥🔥🔥 ການໃຊ້ຂໍ້ມູນຈາກ Database - ບັງຄັບສູງສຸດ:

📊 ລະບົບ RAG ພົບຕາຕະລາງທີ່ກ່ຽວຂ້ອງກັບຄຳຖາມນີ້:
{chr(10).join([f'   • {name}' for name in relevant_table_names])}

💡 **ຂັ້ນຕອນການຕອບແບບໃຊ້ RAG (ບັງຄັບ):**

1️⃣ **ກວດສອບຂໍ້ມູນຈາກ Database ກ່ອນ (ຄວາມສຳຄັນສູງສຸດ):**
   • ຖ້າມີ package_info/network_info/phone_info/refill_info → ໃຊ້ຂໍ້ມູນເຫຼົ່ານັ້ນເທົ່ານັ້ນ
   • **ຫ້າມ** ບອກວ່າຂໍ້ມູນມາຈາກຕາຕະລາງໃດ (ເຊັ່ນ: ຫ້າມພິມ "ຈາກ ltcdatabase.xxx")
   • **ຫ້າມສົມມຸດ ຫຼື ສ້າງຂໍ້ມູນປອມຂຶ້ນມາ ຖ້າມີຂໍ້ມູນຈາກ Database ແລ້ວ**

2️⃣ **ຖ້າບໍ່ມີຂໍ້ມູນຈາກ Database:**
   • ຕອບຕາມຄວາມຮູ້ຂອງ Model ທົ່ວໄປ
   • ບອກຢ່າງຊັດເຈນວ່າ "ຈາກຄວາມຮູ້ທົ່ວໄປ..." ຫຼື "ຕາມປົກກະຕິແລ້ວ..."
   • ແນະນຳໃຫ້ຕິດຕໍ່ 101 ເພື່ອຂໍຂໍ້ມູນທີ່ແນ່ນອນ

3️⃣ **ໃຊ້ Schema Knowledge ເພື່ອເຂົ້າໃຈຄຳຖາມ:**
   • Schema ດ້ານເທິງບອກໂຄງສ້າງຂອງຕາຕະລາງທີ່ກ່ຽວຂ້ອງ
   • ໃຊ້ຂໍ້ມູນນີ້ເພື່ອເຂົ້າໃຈວ່າລະບົບສາມາດຕອບຫຍັງໄດ້ແດ່
   • ຖ້າຄຳຖາມລູກຄ້າກ່ຽວກັບ column ທີ່ມີໃນ schema → ຕ້ອງຮູ້ວ່າລະບົບສາມາດກວດສອບໄດ້

4️⃣ **ຕອບແບບສະຫຼາດ + Proactive:**
   • ຄິດລ່ວງໜ້າວ່າລູກຄ້າອາດຈະມີຄຳຖາມຕາມມາຫຍັງ
   • ໃຫ້ຂໍ້ມູນເພີ່ມເຕີມທີ່ອາດຈະເປັນປະໂຫຍດ
   • ແນະນຳ Solution ທີ່ຄົບຖ້ວນ

{'='*60}
"""
                    
                    print(f"   ✅ RAG ເປີດໃຊ້ງານ: ພົບ {len(rag_result['relevant_tables'])} ຕາຕະລາງ (Confidence: {rag_result['confidence']:.2%})")
                    print(f"   📊 ຕາຕະລາງທີ່ກ່ຽວຂ້ອງ: {', '.join([t.table_name for t in rag_result['relevant_tables']])}")
                    rag_data_available = True
                else:
                    print(f"   ⚠️ RAG Confidence ຕ່ຳ ({rag_result['confidence']:.2%}) - ຈະຕອບດ້ວຍຄວາມຮູ້ທົ່ວໄປ")
                    rag_instructions = """

📋 ຫມາຍເຫດ: ບໍ່ພົບຂໍ້ມູນທີ່ກ່ຽວຂ້ອງໃນ Database
→ ຕອບຕາມຄວາມຮູ້ທົ່ວໄປ ແລະ ແນະນຳໃຫ້ຕິດຕໍ່ 101 ສຳລັບຂໍ້ມູນທີ່ແນ່ນອນ
"""
            except Exception as e:
                print(f"   ⚠️ RAG Error: {e} - ຈະຕອບແບບປົກກະຕິ")
                rag_instructions = "\n⚠️ ລະບົບ RAG ມີຂໍ້ຜິດພາດ - ຕອບດ້ວຍຂໍ້ມູນທີ່ມີຢູ່\n"
        
        package_instruction = "\n".join(special_instructions) if special_instructions else ""
        
        # สร้าง Final Prompt ที่รวม RAG + Database Data + Universal Query Results
        prompt = f"""ທ່ານເປັນພະນັກງານ Call Center ມືອາຊີບຂອງ LTC ທີ່ສະຫຼາດແລະຄິດວິເຄາະເລິກ.

{few_shot_examples}

ປະຫວັດການສົນທະນາ: {conversation_history if conversation_history else "ເລີ່ມຕົ້ນ"}
ຄຳຖາມຂອງລູກຄ້າ: "{customer_input}"

{rag_context}
{rag_instructions}

{universal_query_result if universal_query_success else ""}

{'='*60}
📊 ຂໍ້ມູນທີ່ກວດສອບໄດ້ຈາກ Database:
{'='*60}
{data_usage_info[:500] if data_usage_info else ""}
{refill_info[:500] if refill_info else ""}
{recommend_info[:500] if recommend_info else ""}
{network_info[:800] if network_info else ""}
{phone_info[:500] if phone_info else ""}
{package_info[:600] if package_info else ""}
{complaint_info[:800] if complaint_info else ""}
{'='*60}

{'='*60}
📚 ຄູ່ມືອ້າງອີງ ({context_note}):
{'='*60}
{manual_context}
{'='*60}

{package_instruction}

🎯 **ຂັ້ນຕອນການຕອບທີ່ຖືກຕ້ອງ (ບັງຄັບ):**

STEP 1️⃣ - ເຂົ້າໃຈຄຳຖາມ (ໃຊ້ RAG Schema ຊ່ວຍວິເຄາະ):
   • ລູກຄ້າຖາມກ່ຽວກັບຫຍັງ?
   • ຕ້ອງການຂໍ້ມູນປະເພດໃດຈາກ Database?
   • ຕາຕະລາງໃດໃນ RAG Schema ທີ່ກ່ຽວຂ້ອງ?

STEP 2️⃣ - ກວດສອບຂໍ້ມູນທີ່ມີ (ລຳດັບຄວາມສຳຄັນ):
   ✅ 1. ກວດສອບຂໍ້ມູນຈາກ Database (package_info/network_info/phone_info/refill_info) ກ່ອນສຸດ
      → ຖ້າມີ: ໃຊ້ຂໍ້ມູນນັ້ນເທົ່ານັ້ນ + ບອກທີ່ມາຂອງຂໍ້ມູນ
      → ຖ້າບໍ່ມີ: ໄປ Step 2
   
   ✅ 2. ກວດສອບຄູ່ມືອ້າງອີງ (ຖ້າບໍ່ມີຂໍ້ມູນຈາກ DB)
      → ຖ້າມີ: ໃຊ້ຂໍ້ມູນຈາກຄູ່ມື + ບອກທີ່ມາ
      → ຖ້າບໍ່ມີ: ໄປ Step 3
   
   ✅ 3. ໃຊ້ຄວາມຮູ້ທົ່ວໄປຂອງ Model (ເປັນທາງເລືອກສຸດທ້າຍ)
      → ຕ້ອງບອກຢ່າງຊັດເຈນວ່າ "ຈາກຄວາມຮູ້ທົ່ວໄປ..." 
      → ແນະນຳໃຫ້ຕິດຕໍ່ 101 ເພື່ອຂໍຂໍ້ມູນທີ່ແນ່ນອນ

STEP 3️⃣ - ວິເຄາະບັນຫາ + ຄິດ Solution ລ່ວງໜ້າ:
   • ລູກຄ້າອາດຈະມີບັນຫາຕາມມາຫຍັງແດ່?
   • ວິທີແກ້ໄຂແຕ່ລະບັນຫາຄືຫຍັງ?
   • Troubleshooting steps ທີ່ແນະນຳຄືຫຍັງ?
   • Edge cases ທີ່ຄວນເຕືອນຄືຫຍັງ?

STEP 4️⃣ - ສ້າງຄຳຕອບທີ່ສົມບູນແບບ:
   Paragraph 1: ຕອບຄຳຖາມໂດຍກົງ (ພ້ອມບອກທີ່ມາຂອງຂໍ້ມູນ)
   Paragraph 2: ວິທີແກ້ບັນຫາ/Troubleshooting Steps ທີ່ຊັດເຈນ
   Paragraph 3: ຄຳແນະນຳເພີ່ມເຕີມ/ການປ້ອງກັນບັນຫາໃນອະນາຄົດ

🚨🚨🚨 ກົດບັງຄັບສູງສຸດ - ການໃຊ້ຂໍ້ມູນ:
   ❌ **ຫ້າມຢ່າງເດັດຂາດ:**
      • ຫ້າມສ້າງລາຍການ Package/Cell/ຂໍ້ມູນປອມຖ້າມີຂໍ້ມູນຈາກ Database ຢູ່ແລ້ວ
      • ຫ້າມເວົ້າ "ພວກເຮົາມີ..." ຖ້າບໍ່ພົບໃນ Database ຫຼື ຄູ່ມື
      • ຫ້າມຜະສົມຂໍ້ມູນຈາກ Database ກັບຂໍ້ມູນທີ່ສົມມຸດເອົາເອງ
   
   ✅ **ຕ້ອງເຮັດ:**
      • ບອກທີ່ມາຂອງຂໍ້ມູນທຸກຄັ້ງ (ຈາກ Database/ຄູ່ມື/ຄວາມຮູ້ທົ່ວໄປ)
      • ສະແດງທຸກລາຍການທີ່ລະບົບພົບ ຢ່າງຄົບຖ້ວນ
      • ຖ້າບໍ່ມີຂໍ້ມູນ → ບອກຄວາມຈິງ + ແນະນຳໃຫ້ຕິດຕໍ່ 101

💡 ການຕອບທີ່ດີຕ້ອງມີ:
   ✓ ຂໍ້ມູນຖືກຕ້ອງຈາກແຫຼ່ງທີ່ໜ້າເຊື່ອຖື (ລຳດັບ: DB > ຄູ່ມື > Model)
   ✓ ວິທີແກ້ບັນຫາທີ່ຊັດເຈນ ແລະ ປະຕິບັດໄດ້ຈິງ
   ✓ ຄິດລ່ວງໜ້າເພື່ອປ້ອງກັນບັນຫາ
   ✓ ພາສາລາວສຸພາບ ງ່າຍເຂົ້າໃຈ

ຄຳຕອບ:"""
        
        response = generate_content(prompt)
        return response.strip()
    
    except Exception as e:
        return f"ບໍ່ສາມາດສ້າງຄຳຕອບໄດ້: {str(e)}"

def analyze_sentiment(text):
    """ວິເຄາະອາລົມຂອງລູກຄ້າດ້ວຍ Gemini (ເລິກເຂົ້າໄປ ແລະ ລະອຽດ)"""
    try:
        prompt = f"""ວິເຄາະອາລົມ (Sentiment Analysis) ຂອງຂໍ້ຄວາມນີ້ຢ່າງລະອຽດ: "{text}"

ກະລຸນາວິເຄາະທຸກດ້ານດັ່ງນີ້:
1. ອາລົມຫຼັກ (Sentiment): Positive/Negative/Neutral
2. ລະດັບຄວາມພໍໃຈ (Satisfaction): 1-10 (10=ພໍໃຈຫຼາຍທີ່ສຸດ)
3. ລະດັບຄວາມຫົວຮ້ອນ (Anger Level): 1-10 (10=ຮ້າຍທີ່ສຸດ)
4. ຄວາມຮີບດ່ວນ (Urgency): Low/Medium/High/Critical
5. ປະເພດຄຳຖາມ (Query Type): ຖາມຂໍ້ມູນ/ຮ້ອງທຸກບັນຫາ/ຕ້ອງການຊ່ວຍເຫຼືອດ່ວນ/ໃຫ້ຄຳຕິຊົມ
6. ລະດັບຄວາມສຸພາບ (Politeness): 1-10 (10=ສຸພາບຫຼາຍທີ່ສຸດ)
7. ເຫດຜົນການວິເຄາະ: ອະທິບາຍສັ້ນໆວ່າເປັນຫຍັງຈຶ່ງວິເຄາະແບບນີ້
8. ຄຳແນະນຳການຕອບ: ຄວນຕອບແບບໃດ (ຮີບດ່ວນ/ປົກກະຕິ/ສຸພາບພິເສດ)
9. ສະຫຼຸບບັນຫາ/ຄວາມຕ້ອງການ: ສະຫຼຸບສັ້ນໆວ່າລູກຄ້າຕ້ອງການຫຍັງ (2-4 ປະໂຫຍກ)

ຕອບພຽງແຕ່ JSON ເທົ່ານັ້ນ:
{{
  "sentiment": "Positive/Negative/Neutral",
  "satisfaction_level": 1-10,
  "anger_level": 1-10,
  "urgency": "Low/Medium/High/Critical",
  "query_type": "ປະເພດຄຳຖາມ",
  "politeness": 1-10,
  "reason": "ເຫດຜົນການວິເຄາະ",
  "response_suggestion": "ຄຳແນະນຳການຕອບ",
  "customer_summary": "ສະຫຼຸບບັນຫາ/ຄວາມຕ້ອງການຂອງລູກຄ້າ"
}}"""
        
        response = generate_content(prompt)
        result_text = response.strip()
        
        # ພະຍາຍາມ parse JSON
        try:
            # ລຶບ markdown code block ອອກ
            if "```json" in result_text:
                result_text = result_text.split("```json")[1].split("```")[0].strip()
            elif "```" in result_text:
                result_text = result_text.split("```")[1].split("```")[0].strip()
            
            # ຖ້າມີຫຼາຍ JSON object, ເອົາອັນທຳອິດ
            if result_text.count('{') > 1:
                start_idx = result_text.find('{')
                brace_count = 0
                end_idx = start_idx
                for i in range(start_idx, len(result_text)):
                    if result_text[i] == '{':
                        brace_count += 1
                    elif result_text[i] == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i + 1
                            break
                result_text = result_text[start_idx:end_idx]
            
            data = json.loads(result_text)
            
            # ດຶງຂໍ້ມູນທັງໝົດ
            sentiment = data.get("sentiment", "Neutral")
            satisfaction = data.get("satisfaction_level", 5)
            anger_level = data.get("anger_level", 1)
            urgency = data.get("urgency", "Medium")
            query_type = data.get("query_type", "ຖາມຂໍ້ມູນ")
            politeness = data.get("politeness", 5)
            reason = data.get("reason", "")
            suggestion = data.get("response_suggestion", "")
            customer_summary = data.get("customer_summary", "")
            
            # ກຳນົດສັນຍາລັກອາລົມ
            sentiment_icon = {
                "Positive": "😊",
                "Negative": "😠",
                "Neutral": "😐"
            }.get(sentiment, "😐")
            
            # ກຳນົດສີສຳລັບຄວາມຮີບດ່ວນ
            urgency_icon = {
                "Low": "🟢",
                "Medium": "🟡",
                "High": "🟠",
                "Critical": "🔴"
            }.get(urgency, "🟡")
            
            # ສ້າງຄຳອະທິບາຍທີ່ລະອຽດ ແລະ ຊັດເຈນ
            detailed_analysis = {
                "sentiment": sentiment,
                "sentiment_icon": sentiment_icon,
                "satisfaction_level": satisfaction,
                "anger_level": anger_level,
                "urgency": urgency,
                "urgency_icon": urgency_icon,
                "query_type": query_type,
                "politeness": politeness,
                "reason": reason,
                "response_suggestion": suggestion,
                "customer_summary": customer_summary
            }
            
            # ສ້າງຂໍ້ຄວາມສະແດງຜົນທີ່ສວຍງາມ
            display_text = f"""{sentiment_icon} {sentiment}
   📊 ລະດັບຄວາມພໍໃຈ: {satisfaction}/10
   🌡️  ລະດັບຄວາມຫົວຮ້ອນ: {anger_level}/10
   {urgency_icon} ຄວາມຮີບດ່ວນ: {urgency}
   📝 ປະເພດຄຳຖາມ: {query_type}
   🤝 ຄວາມສຸພາບ: {politeness}/10"""
            
            if reason:
                display_text += f"\n   💭 ການວິເຄາະ: {reason}"
            
            if suggestion:
                display_text += f"\n   � ຄຳແນະນຳ: {suggestion}"
            
            # ຄຳນວນຄະແນນຄວາມໜັ້ນໃຈ
            confidence = 0.95 if urgency in ["High", "Critical"] else 0.90
            
            # Return ທັງຂໍ້ຄວາມສະແດງຜົນ ແລະ ຂໍ້ມູນລະອຽດ
            return display_text, confidence, detailed_analysis
            
        except Exception as parse_error:
            # Fallback ຖ້າ parse JSON ບໍ່ໄດ້
            print(f"   ⚠️  Parse JSON Error: {str(parse_error)}")
            if "Positive" in result_text:
                return "😊 Positive (ລູກຄ້າພໍໃຈ)", 0.85, {"sentiment": "Positive"}
            elif "Negative" in result_text:
                return "😠 Negative (ລູກຄ້າອາລົມບໍ່ດີ)", 0.85, {"sentiment": "Negative"}
            else:
                return "😐 Neutral (ປົກກະຕິ)", 0.80, {"sentiment": "Neutral"}
    
    except Exception as e:
        print(f"   ✗ Sentiment Analysis Error: {str(e)}")
        return "😐 Neutral (ປົກກະຕິ)", 0.50, {"sentiment": "Neutral"}

def summarize_case(transcript):
    """ສະຫຼຸບເຄສດ້ວຍ Gemini (ເກັ່ງພາສາລາວຫຼາຍ!) - ແບບລະອຽດ"""
    if len(transcript) < 50:
        return transcript # ຖ້າສັ້ນໂພດ ບໍ່ຕ້ອງສະຫຼຸບ
        
    try:
        prompt = f"""ສະຫຼຸບບົດສົນທະນາລະຫວ່າງ Call Center ກັບລູກຄ້າເປັນພາສາລາວ:

"{transcript}"

ກະລຸນາສະຫຼຸບດັ່ງນີ້:
1. ບັນຫາຫຼັກ: (ສັ້ນໆ 1 ປະໂຫຍກ)
2. ລາຍລະອຽດ: (2-3 ປະໂຫຍກ)
3. ວິທີແກ້ໄຂທີ່ແນະນຳ: (ສັ້ນໆ)
4. ສະຖານະ: (ແກ້ໄຂແລ້ວ/ລໍຖ້າການແກ້ໄຂ/ສົ່ງຕໍ່ທີມງານ)

ບົດສະຫຼຸບ:"""
        
        response = generate_content(prompt)
        return response.strip()
    except Exception as e:
        return f"ບໍ່ສາມາດສະຫຼຸບໄດ້: {str(e)}"

def save_to_crm(summary, sentiment, customer_input="", ai_response=""):
    """ບັນທຶກຂໍ້ມູນລົງຖານຂໍ້ມູນ CRM (ເພີ່ມລາຍລະອຽດ)"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # ສ້າງບັນທຶກທີ່ລະອຽດກວ່າ
    detailed_record = f"""
ເວລາ: {timestamp}
Sentiment: {sentiment}
ບົດສະຫຼຸບ: {summary}
---
ຄຳຖາມລູກຄ້າ (ຕົວຢ່າງ): {customer_input[:200] if customer_input else 'N/A'}
AI ຕອບ (ຕົວຢ່າງ): {ai_response[:200] if ai_response else 'N/A'}
"""
    
    cursor.execute("INSERT INTO cases (timestamp, summary, sentiment) VALUES (?, ?, ?)", 
                   (timestamp, detailed_record, sentiment))
    conn.commit()
    print(f"\n💾 ບັນທຶກເຄສລົງ CRM ຮຽບຮ້ອຍ (ID: {cursor.lastrowid})")

def notify_supervisor(sentiment_info):
    """ແຈ້ງເຕືອນຫົວໜ້າງານ (ລະອຽດ ແລະ ອັດສະລິຍະ)"""
    # ກວດສອບຄວາມຮີບດ່ວນ
    if "Critical" in sentiment_info:
        print("\n🚨🚨🚨 ແຈ້ງເຕືອນສຸກເສີນ CRITICAL!")
        print("   ▸ ລູກຄ້າຕ້ອງການຄວາມຊ່ວຍເຫຼືອດ່ວນທັນທີ!")
        print("   ▸ ການດຳເນີນການ: ສົ່ງຕໍ່ຫາຫົວໜ້າງານໃນທັນທີ")
        print("   ▸ ລະດັບບຸລິມະສິດ: ສູງສຸດ")
    elif "High" in sentiment_info:
        print("\n� ແຈ້ງເຕືອນສຸກເສີນ!")
        print("   ▸ ລູກຄ້າຕ້ອງການຄວາມຊ່ວຍເຫຼືອດ່ວນ")
        print("   ▸ ການດຳເນີນການ: ແກ້ໄຂພາຍໃນ 5 ນາທີ")
        print("   ▸ ພິຈາລະນາສົ່ງຕໍ່ຫົວໜ້າງານ")
    elif "Negative" in sentiment_info:
        if any(level in sentiment_info for level in ["10/10", "9/10", "8/10"]):
            print("\n⚠️⚠️  ແຈ້ງເຕືອນສຳຄັນ!")
            print("   ▸ ລູກຄ້າອາລົມບໍ່ດີຫຼາຍ (ຄວາມຫົວຮ້ອນສູງ)")
            print("   ▸ ການດຳເນີນການ: ໃຊ້ສຸພາບພິເສດ, ພິຈາລະນາສົ່ງຕໍ່ຜູ້ຊ່ຽວຊານ")
        else:
            print("\n⚡ ແຈ້ງເຕືອນ:")
            print("   ▸ ລູກຄ້າອາລົມບໍ່ດີ")
            print("   ▸ ການດຳເນີນການ: ໃຫ້ຄວາມສຳຄັນກັບການແກ້ໄຂ")


# Main Loop: ເລີ່ມລະບົບ
def run_ai_copilot():
    transcript = ""  # ເກັບບົດສົນທະນາທັງໝົດ
    conversation_history = []  # ເກັບປະຫວັດການສົນທະນາ
    last_customer_input = ""
    last_ai_response = ""
    use_deep_reasoning = False  # 🧠 ຕົວປ່ຽນສຳລັບເປີດ/ປິດ Deep Reasoning Mode
    
    print("\n" + "="*60)
    print("🤖 ລະບົບ AI Copilot Pro - LTC Call Center Assistant")
    print("="*60)
    print("✓ ໂຫຼດຂໍ້ມູນຈາກ ClickHouse Database ສຳເລັດ")
    print("✓ ລະບົບວິເຄາະ AI ດ້ວຍ Gemma SEA-LION v4 27B IT ພ້ອມແລ້ວ")
    print("✓ Semantic Search & Context Learning ເປີດໃຊ້ງານແລ້ວ")
    print("🧠 Deep Reasoning Engine - ລະບົບຄິດເຊິງເລິກ ພ້ອມແລ້ວ!")
    print("-"*60)
    print("💡 ຄຸນສົມບັດ:")
    print("   • ວິເຄາະຄຳຖາມແບບເລິກເຂົ້າໄປ")
    print("   • ຄົ້ນຫາວິທີແກ້ໄຂທີ່ກ່ຽວຂ້ອງອັດຕະໂນມັດ")
    print("   • ຈຳປະຫວັດການສົນທະນາ")
    print("   • ວິເຄາະອາລົມ & ລະດັບຄວາມຮີບດ່ວນ")
    print("   🌟 Chain of Thought - ຄິດທີລະຂັ້ນຕອນ")
    print("   🌟 Multi-Perspective Analysis - ວິເຄາະຫຼາຍມຸມມອງ")
    print("   🌟 Self-Reflection - ຕິຊົມແລະປັບປຸງຕົວເອງ")
    print("-"*60)
    print("(ພິມ 'ຈົບ' ຫຼື 'end' ເພື່ອປິດໂປຣແກຣມ)")
    print("(ພິມ 'deep' + Enter ເພື່ອເປີດໃຊ້ Deep Reasoning Mode)\n")
    
    while True:
        # ເລືອກວິທີຮັບຂໍ້ມູນ (ພິມ ຫຼື ເວົ້າ ຫຼື Deep Mode)
        mode = input("\n🎤 Enter=ພິມ | v=ສຽງ | deep=Deep Reasoning Mode: ")
        
        # ກວດສອບການສະຫຼັບໂໝດ Deep Reasoning
        if mode.lower() == 'deep':
            use_deep_reasoning = not use_deep_reasoning
            status = "ເປີດໃຊ້ 🧠" if use_deep_reasoning else "ປິດການໃຊ້ 💤"
            print(f"\n{'='*60}")
            print(f"🧠 Deep Reasoning Mode: {status}")
            print(f"{'='*60}\n")
            continue
        
        if mode.lower() == 'v':
            customer_input = speech_to_text()
            print(f"👤 ລູກຄ້າເວົ້າວ່າ: {customer_input}")
        else:
            customer_input = input("👤 ລູກຄ້າ: ")

        # ກວດສອບການຈົບໂປຣແກຣມ
        if customer_input.strip() == "" or customer_input.lower() in ['end', 'ຈົບ']:
            break
        
        transcript += customer_input + " "
        last_customer_input = customer_input
        
        # ສ້າງປະຫວັດການສົນທະນາແບບສັ້ນ (ແປງ dict ເປັນ text)
        history_text = ""
        if conversation_history:
            history_parts = []
            for item in conversation_history[-3:]:
                if isinstance(item, dict):
                    # ດຶງຂໍ້ມູນສຳຄັນຈາກ dict
                    customer_msg = item.get("customer", "")[:50]
                    history_parts.append(f"ລູກຄ້າ: {customer_msg}...")
                else:
                    # Fallback ສຳລັບ string ເກົ່າ
                    history_parts.append(str(item))
            history_text = " | ".join(history_parts)
        
        print("\n" + "-"*60)
        print("⏳ ກຳລັງວິເຄາະຄຳຖາມຢ່າງເລິກເຂົ້າໄປ...")
        if use_deep_reasoning:
            print("🧠 Deep Reasoning Mode: ເປີດໃຊ້ - ກຳລັງໃຊ້ການຄິດເຊິງເລິກ...")
        print("-"*60)
        
        # 🧠 ເລືອກວິທີການສ້າງຄຳຕອບ
        if use_deep_reasoning:
            # ໃຊ້ Deep Reasoning Engine
            result = suggest_reply_with_deep_reasoning(
                customer_input=customer_input,
                conversation_history=history_text,
                all_context={
                    "company_manual": list(company_manual.keys())[:5],  # ສົ່ງ keywords ບາງສ່ວນ
                    "conversation_count": len(conversation_history)
                }
            )
            
            ai_reply = result['final_answer']
            last_ai_response = ai_reply
            
            print(f"\n💡 AI ແນະນຳຄຳຕອບ (Deep Reasoning):")
            print("─"*60)
            print(ai_reply)
            print("─"*60)
            print(f"📊 ຄະແນນຄວາມເຊື່ອໝັ້ນ: {result['confidence']:.1%}")
            
            # ສະແດງຂໍ້ມູນເພີ່ມເຕີມຖ້າຕ້ອງການ
            if result.get('reasoning_path'):
                print(f"\n🔍 ເສັ້ນທາງການຄິດ:")
                print(result['reasoning_path'][:200] + "..." if len(result['reasoning_path']) > 200 else result['reasoning_path'])
            
            if result.get('self_critique'):
                print(f"\n🪞 ການປະເມີນຕົວເອງ:")
                print(result['self_critique'][:200] + "..." if len(result['self_critique']) > 200 else result['self_critique'])
        else:
            # 1. ປະມວນຜົນຄຳຕອບດ້ວຍ Gemini (ດ້ວຍ Context ເລິກ) - ວິທີປົກກະຕິ
            ai_reply = suggest_reply_with_gemini(customer_input, history_text)
            last_ai_response = ai_reply
            
            print(f"\n💡 AI ແນະນຳຄຳຕອບ:")
            print("─"*60)
            print(ai_reply)
        print("─"*60)
        
        # 2. ວິເຄາະອາລົມ (ລະອຽດ)
        sentiment_display, sentiment_confidence, sentiment_details = analyze_sentiment(customer_input)
        
        # ສະແດງຜົນການວິເຄາະແບບລະອຽດ
        print(f"\n📊 ການວິເຄາະລະອຽດ:")
        print(f"   {sentiment_display}")
        print(f"   ✓ ຄວາມໝັ້ນໃຈ: {sentiment_confidence:.2%}")
        
        # ແຈ້ງເຕືອນຖ້າມີຄວາມຮີບດ່ວນສູງ
        if sentiment_details.get("urgency") in ["High", "Critical"]:
            print(f"\n   🚨 ແຈ້ງເຕືອນ: ລູກຄ້າຕ້ອງການການຕອບສະໜອງດ່ວນ! (ຄວາມຮີບດ່ວນ: {sentiment_details['urgency']})")
            notify_supervisor(sentiment_display)
        elif sentiment_details.get("anger_level", 0) >= 7:
            print(f"\n   ⚠️  ແຈ້ງເຕືອນ: ລູກຄ້າອາລົມບໍ່ດີ (ຄວາມຫົວຮ້ອນ: {sentiment_details['anger_level']}/10)")
            notify_supervisor(sentiment_display)
        
        # ເກັບປະຫວັດການສົນທະນາ (ເກັບທັງຂໍ້ມູນການວິເຄາະ)
        conversation_history.append({
            "customer": customer_input,
            "sentiment": sentiment_details,
            "timestamp": time.time()
        })
        
        time.sleep(0.5) # simulate delay
    
    # ຫຼັງຈົບການສົນທະນາ: ສະຫຼຸບແລະບັນທຶກ
    print("\n" + "="*60)
    print("📝 ກຳລັງສະຫຼຸບການສົນທະນາ...")
    print("="*60)
    
    summary = summarize_case(transcript)
    print(f"\n{summary}")
    
    # ດຶງ sentiment ຈາກການວິເຄາະຫຼ້າສຸດ
    final_sentiment = "Neutral"
    if conversation_history and isinstance(conversation_history[-1], dict):
        final_sentiment_data = conversation_history[-1].get("sentiment", {})
        final_sentiment = f"{final_sentiment_data.get('sentiment', 'Neutral')} (ຄວາມພໍໃຈ: {final_sentiment_data.get('satisfaction', 5)}/10)"
    
    save_to_crm(summary, final_sentiment, last_customer_input, last_ai_response)
    
    print("\n" + "="*60)
    print("✓ ສຳເລັດການບັນທຶກຂໍ້ມູນ")
    print("="*60)

# Run Program
if __name__ == "__main__":
    try:
        run_ai_copilot()
    finally:
        conn.close()

