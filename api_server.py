# -*- coding: utf-8 -*-
"""
FastAPI Server สำหรับเชื่อมต่อ Streamlit กับ AI Backend
เพิ่มเติมจาก api_final.py โดยไม่ลบ code เดิม
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime
import uvicorn

# Import functions จาก api_final.py
from api_final import (
    suggest_reply_with_gemini,
    analyze_sentiment,
    detect_phone_query,
    detect_price_query,
    detect_network_speed_query,
    check_phone_history,
    check_phone_location,
    check_network_speed,
    check_data_usage_pattern,
    check_refill_history,
    get_recommended_packages,
    search_packages_by_price,
    save_to_crm,
    summarize_case
)

# สร้าง FastAPI app
app = FastAPI(
    title="LTC AI Copilot API",
    description="API สำหรับ AI Copilot Call Center System",
    version="1.0.0"
)

# เพิ่ม CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # อนุญาตทุก origin (สำหรับ development)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models สำหรับ request/response
class ChatRequest(BaseModel):
    message: str
    conversation_history: Optional[List[Dict]] = []

class ChatResponse(BaseModel):
    response: str
    sentiment: Dict
    additional_info: Optional[Dict] = None

class PhoneQueryRequest(BaseModel):
    phone_number: str
    query_type: str = "both"  # history, location, both

class PackageQueryRequest(BaseModel):
    price: Optional[int] = None
    price_range: Optional[List[int]] = None
    query_type: str = "all"  # exact, range, all

class NetworkQueryRequest(BaseModel):
    phone_number: str

# Health check endpoint
@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "LTC AI Copilot API",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# Main chat endpoint
@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint - ວິເຄາະຄຳຖາມແລະຕອບກັບລູກຄ້າ
    """
    try:
        # สร้าง conversation history text
        history_text = ""
        if request.conversation_history:
            history_parts = []
            for item in request.conversation_history[-3:]:
                if isinstance(item, dict):
                    customer_msg = item.get("customer", "")[:50]
                    history_parts.append(f"ລູກຄ້າ: {customer_msg}...")
            history_text = " | ".join(history_parts)
        
        # ວິເຄາະອາລົມ
        sentiment_display, sentiment_confidence, sentiment_details = analyze_sentiment(request.message)
        
        # ສ້າງຄຳຕອບດ້ວຍ AI
        ai_response = suggest_reply_with_gemini(request.message, history_text)
        
        return ChatResponse(
            response=ai_response,
            sentiment=sentiment_details,
            additional_info={
                "sentiment_display": sentiment_display,
                "confidence": sentiment_confidence
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Phone query endpoint
@app.post("/api/phone/query")
async def phone_query(request: PhoneQueryRequest):
    """
    ກວດສອບຂໍ້ມູນເບີໂທ - ປະຫວັດ ແລະ ທີ່ຢູ່
    """
    try:
        result = {}
        
        if request.query_type in ["history", "both"]:
            history = check_phone_history(request.phone_number)
            result["history"] = history if history else []
        
        if request.query_type in ["location", "both"]:
            location = check_phone_location(request.phone_number)
            result["location"] = location
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Package search endpoint
@app.post("/api/package/search")
async def package_search(request: PackageQueryRequest):
    """
    ຄົ້ນຫາ Package ຕາມລາຄາ
    """
    try:
        packages = []
        
        if request.query_type == "exact" and request.price:
            packages = search_packages_by_price(exact_price=request.price)
        elif request.query_type == "range" and request.price_range:
            packages = search_packages_by_price(price_range=request.price_range)
        else:
            packages = search_packages_by_price()[:10]
        
        return {
            "packages": packages,
            "count": len(packages),
            "query_type": request.query_type
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Network speed check endpoint
@app.post("/api/network/check")
async def network_check(request: NetworkQueryRequest):
    """
    ກວດສອບຄວາມໄວເນັດ ແລະ Cell ID
    """
    try:
        speed_data = check_network_speed(request.phone_number)
        return speed_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Data usage pattern endpoint
@app.post("/api/data/usage")
async def data_usage(request: NetworkQueryRequest):
    """
    ກວດສອບພຶດຕິກຳການໃຊ້ເນັດ
    """
    try:
        usage_data = check_data_usage_pattern(request.phone_number)
        return usage_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Refill history endpoint
@app.post("/api/refill/history")
async def refill_history(request: NetworkQueryRequest):
    """
    ກວດສອບປະຫວັດການເຕີມເງິນ
    """
    try:
        refill_data = check_refill_history(request.phone_number)
        return refill_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Recommended packages endpoint
@app.post("/api/package/recommend")
async def package_recommend(request: NetworkQueryRequest):
    """
    ແນະນຳ Package ທີ່เໝາະສົມ
    """
    try:
        recommend_data = get_recommended_packages(request.phone_number)
        return recommend_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Sentiment analysis endpoint
@app.post("/api/sentiment/analyze")
async def sentiment_analyze(request: ChatRequest):
    """
    ວິເຄາະອາລົມຂອງລູກຄ້າ
    """
    try:
        sentiment_display, sentiment_confidence, sentiment_details = analyze_sentiment(request.message)
        
        return {
            "sentiment_display": sentiment_display,
            "confidence": sentiment_confidence,
            "details": sentiment_details
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

# Summarize conversation endpoint
@app.post("/api/conversation/summarize")
async def conversation_summarize(request: ChatRequest):
    """
    ສະຫຼຸບການສົນທະນາ
    """
    try:
        # ລວມປະຫວັດການສົນທະນາທັງໝົດ
        full_transcript = request.message
        if request.conversation_history:
            for item in request.conversation_history:
                if isinstance(item, dict):
                    full_transcript += " " + item.get("customer", "")
        
        summary = summarize_case(full_transcript)
        
        return {
            "summary": summary,
            "timestamp": str(datetime.now())
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ເກີດຂໍ້ຜິດພາດ: {str(e)}")

if __name__ == "__main__":
    print("="*60)
    print("🚀 Starting LTC AI Copilot API Server...")
    print("="*60)
    print("📡 API Server: http://localhost:8000")
    print("📚 API Docs: http://localhost:8000/docs")
    print("🔧 Health Check: http://localhost:8000/health")
    print("="*60)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
