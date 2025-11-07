from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr
from typing import List, Optional, Dict
from datetime import datetime, timedelta
import uvicorn
import os
from dotenv import load_dotenv
import logging
from langchain_openai import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import json
import asyncio
from supabase import create_client, Client

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="ParentConnect API",
    description="Agentic AI Feedback Platform for University Parents",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Supabase client
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_ANON_KEY")
supabase: Client = create_client(supabase_url, supabase_key)

# LangChain setup
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    print("Warning: OpenAI API key not found. Using mock responses.")
    llm = None
else:
    llm = OpenAI(temperature=0.3, openai_api_key=openai_api_key)

# Pydantic models
class FeedbackSubmission(BaseModel):
    title: str
    content: str
    parent_name: str
    parent_email: EmailStr
    student_name: Optional[str] = None
    student_id: Optional[str] = None

class FeedbackResponse(BaseModel):
    id: str
    title: str
    content: str
    category: str
    department: str
    sentiment: str
    confidence: float
    status: str
    parent_name: str
    parent_email: str
    student_name: Optional[str]
    student_id: Optional[str]
    submitted_at: datetime
    tags: List[str]
    priority: str

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class User(BaseModel):
    id: str
    name: str
    email: str
    role: str

# Department mapping
DEPARTMENTS = {
    "academic": "Academic Affairs",
    "financial": "Financial Services",
    "housing": "Housing Services",
    "dining": "Dining Services",
    "health": "Health Services",
    "technology": "IT Services",
    "library": "Library Services",
    "parking": "Parking Services",
    "security": "Campus Security",
    "counseling": "Counseling Services",
    "admissions": "Admissions Office",
    "general": "General Administration"
}

# LangChain prompt templates
SENTIMENT_PROMPT = PromptTemplate(
    input_variables=["feedback_content"],
    template="""
    Analyze the sentiment of the following parent feedback about their child's university experience.
    
    Feedback: {feedback_content}
    
    Provide your analysis in the following JSON format:
    {{
        "sentiment": "positive/negative/neutral",
        "confidence": 0.85,
        "reasoning": "Brief explanation of the sentiment analysis"
    }}
    
    Only respond with valid JSON.
    """
)

CATEGORIZATION_PROMPT = PromptTemplate(
    input_variables=["feedback_content"],
    template="""
    Categorize the following parent feedback and determine the most appropriate university department to handle it.
    
    Feedback: {feedback_content}
    
    Available departments: academic, financial, housing, dining, health, technology, library, parking, security, counseling, admissions, general
    
    Provide your analysis in the following JSON format:
    {{
        "category": "primary category name",
        "department": "department_key",
        "tags": ["tag1", "tag2", "tag3"],
        "priority": "low/medium/high",
        "reasoning": "Brief explanation of categorization"
    }}
    
    Only respond with valid JSON.
    """
)

# Mock AI analysis for when OpenAI API is not available
def mock_sentiment_analysis(content: str) -> Dict:
    # Simple keyword-based mock analysis
    positive_words = ["excellent", "great", "amazing", "wonderful", "helpful", "satisfied"]
    negative_words = ["poor", "terrible", "awful", "disappointed", "frustrated", "unacceptable"]
    
    content_lower = content.lower()
    positive_count = sum(1 for word in positive_words if word in content_lower)
    negative_count = sum(1 for word in negative_words if word in content_lower)
    
    if positive_count > negative_count:
        return {"sentiment": "positive", "confidence": 0.8, "reasoning": "Contains positive language"}
    elif negative_count > positive_count:
        return {"sentiment": "negative", "confidence": 0.8, "reasoning": "Contains negative language"}
    else:
        return {"sentiment": "neutral", "confidence": 0.7, "reasoning": "Balanced or neutral language"}

def mock_categorization(content: str) -> Dict:
    # Simple keyword-based categorization
    content_lower = content.lower()
    
    if any(word in content_lower for word in ["grade", "professor", "class", "course", "academic"]):
        return {
            "category": "Academic",
            "department": "academic",
            "tags": ["academic", "courses"],
            "priority": "medium",
            "reasoning": "Contains academic-related keywords"
        }
    elif any(word in content_lower for word in ["tuition", "fee", "payment", "financial", "billing"]):
        return {
            "category": "Financial",
            "department": "financial",
            "tags": ["financial", "billing"],
            "priority": "high",
            "reasoning": "Contains financial-related keywords"
        }
    elif any(word in content_lower for word in ["dorm", "housing", "residence", "room"]):
        return {
            "category": "Housing",
            "department": "housing",
            "tags": ["housing", "accommodation"],
            "priority": "medium",
            "reasoning": "Contains housing-related keywords"
        }
    elif any(word in content_lower for word in ["food", "dining", "cafeteria", "meal"]):
        return {
            "category": "Dining",
            "department": "dining",
            "tags": ["dining", "food-service"],
            "priority": "low",
            "reasoning": "Contains dining-related keywords"
        }
    else:
        return {
            "category": "General",
            "department": "general",
            "tags": ["general"],
            "priority": "low",
            "reasoning": "General inquiry"
        }

# AI Analysis Functions
async def analyze_sentiment(content: str) -> Dict:
    """Analyze sentiment using LangChain or mock analysis"""
    if llm:
        try:
            chain = LLMChain(llm=llm, prompt=SENTIMENT_PROMPT)
            result = await chain.arun(feedback_content=content)
            return json.loads(result.strip())
        except Exception as e:
            logging.error(f"LangChain sentiment analysis failed: {e}")
            return mock_sentiment_analysis(content)
    else:
        return mock_sentiment_analysis(content)

async def categorize_feedback(content: str) -> Dict:
    """Categorize feedback using LangChain or mock categorization"""
    if llm:
        try:
            chain = LLMChain(llm=llm, prompt=CATEGORIZATION_PROMPT)
            result = await chain.arun(feedback_content=content)
            return json.loads(result.strip())
        except Exception as e:
            logging.error(f"LangChain categorization failed: {e}")
            return mock_categorization(content)
    else:
        return mock_categorization(content)

# Authentication helper
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    # Mock authentication - in production, verify JWT token
    token = credentials.credentials
    if token == "mock_parent_token":
        return User(id="1", name="John Parent", email="parent@example.com", role="parent")
    elif token == "mock_admin_token":
        return User(id="2", name="Admin User", email="admin@university.edu", role="admin")
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials"
        )

# API Routes
@app.get("/")
async def root():
    return {"message": "ParentConnect API is running", "version": "1.0.0"}

@app.post("/auth/login")
async def login(login_data: LoginRequest):
    # Mock authentication
    if login_data.email == "parent@example.com" and login_data.password == "password":
        return {
            "user": {"id": "1", "name": "John Parent", "email": "parent@example.com", "role": "parent"},
            "token": "mock_parent_token"
        }
    elif login_data.email == "admin@university.edu" and login_data.password == "admin":
        return {
            "user": {"id": "2", "name": "Admin User", "email": "admin@university.edu", "role": "admin"},
            "token": "mock_admin_token"
        }
    else:
        raise HTTPException(status_code=401, detail="Invalid credentials")

@app.post("/feedback/submit", response_model=Dict)
async def submit_feedback(
    feedback: FeedbackSubmission,
    current_user: User = Depends(get_current_user)
):
    try:
        # Perform AI analysis
        sentiment_analysis = await analyze_sentiment(feedback.content)
        categorization = await categorize_feedback(feedback.content)
        
        # Create feedback record
        feedback_data = {
            "id": f"fb_{datetime.now().timestamp()}",
            "title": feedback.title,
            "content": feedback.content,
            "category": categorization.get("category", "General"),
            "department": DEPARTMENTS.get(categorization.get("department", "general"), "General Administration"),
            "sentiment": sentiment_analysis.get("sentiment", "neutral"),
            "confidence": sentiment_analysis.get("confidence", 0.5),
            "status": "pending",
            "parent_name": feedback.parent_name,
            "parent_email": feedback.parent_email,
            "student_name": feedback.student_name,
            "student_id": feedback.student_id,
            "submitted_at": datetime.now().isoformat(),
            "tags": categorization.get("tags", []),
            "priority": categorization.get("priority", "medium")
        }
        
        # In production, save to Supabase
        # result = supabase.table('feedback').insert(feedback_data).execute()
        
        return {
            "success": True,
            "message": "Feedback submitted successfully",
            "feedback_id": feedback_data["id"],
            "analysis": {
                "sentiment": sentiment_analysis,
                "categorization": categorization
            }
        }
        
    except Exception as e:
        logging.error(f"Error submitting feedback: {e}")
        raise HTTPException(status_code=500, detail="Failed to submit feedback")

@app.get("/feedback/all")
async def get_all_feedback(current_user: User = Depends(get_current_user)):
    # Mock data - in production, fetch from Supabase
    mock_feedback = [
        {
            "id": "fb_1",
            "title": "Excellent Communication from Faculty",
            "content": "I want to express my sincere appreciation for the exceptional communication from the Computer Science department.",
            "category": "Academic",
            "department": "Academic Affairs",
            "sentiment": "positive",
            "confidence": 0.92,
            "status": "resolved",
            "parent_name": "Sarah Johnson",
            "parent_email": "sarah.johnson@email.com",
            "student_name": "Emma Johnson",
            "student_id": "CS2024001",
            "submitted_at": "2024-01-15T10:30:00",
            "tags": ["communication", "faculty", "academic-progress"],
            "priority": "medium"
        },
        {
            "id": "fb_2",
            "title": "Concerns About Cafeteria Food Quality",
            "content": "I am concerned about the quality of food being served in the university cafeteria.",
            "category": "Dining",
            "department": "Dining Services",
            "sentiment": "negative",
            "confidence": 0.85,
            "status": "in-progress",
            "parent_name": "Michael Chen",
            "parent_email": "michael.chen@email.com",
            "student_name": "Lisa Chen",
            "student_id": "BIO2024002",
            "submitted_at": "2024-01-18T14:15:00",
            "tags": ["cafeteria", "food-quality", "health"],
            "priority": "high"
        }
    ]
    
    return {"feedback": mock_feedback}

@app.get("/feedback/{feedback_id}")
async def get_feedback(feedback_id: str, current_user: User = Depends(get_current_user)):
    # Mock data - in production, fetch from Supabase
    return {
        "id": feedback_id,
        "title": "Sample Feedback",
        "content": "This is a sample feedback content",
        "category": "Academic",
        "department": "Academic Affairs",
        "sentiment": "neutral",
        "confidence": 0.8,
        "status": "pending"
    }

@app.put("/feedback/{feedback_id}/status")
async def update_feedback_status(
    feedback_id: str,
    status: str,
    current_user: User = Depends(get_current_user)
):
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Not authorized")
    
    # In production, update in Supabase
    return {"success": True, "message": f"Feedback {feedback_id} status updated to {status}"}

@app.get("/analytics/sentiment")
async def get_sentiment_analytics(current_user: User = Depends(get_current_user)):
    # Mock analytics data
    return {
        "sentiment_distribution": {
            "positive": 45,
            "negative": 25,
            "neutral": 30
        },
        "trends": [
            {"date": "2024-01-01", "positive": 40, "negative": 30, "neutral": 30},
            {"date": "2024-01-02", "positive": 45, "negative": 25, "neutral": 30},
            {"date": "2024-01-03", "positive": 50, "negative": 20, "neutral": 30}
        ]
    }

@app.get("/analytics/departments")
async def get_department_analytics(current_user: User = Depends(get_current_user)):
    # Mock department analytics
    return {
        "department_feedback_count": {
            "Academic Affairs": 25,
            "Dining Services": 18,
            "Housing Services": 15,
            "Financial Services": 12,
            "General Administration": 8
        }
    }

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)