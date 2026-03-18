import openai
import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from typing import Literal
import json

load_dotenv()

openai.api_key = os.getenv("openai_api_key")

app = FastAPI()

class SummarizeRequest(BaseModel):
    text: str
    length: Literal["short", "medium", "long"] = "medium"

class SummarizeResponse(BaseModel):
    summary: str
    length: str

class AnalyzeRequest(BaseModel):
    text: str

class AnalyzeResponse(BaseModel):
    text: str
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0)

class FlashcardRequest(BaseModel):
    topic: str
    num_cards: int = Field(default=5, le=10, ge=1)

class FlashcardItem(BaseModel):
    question: str
    answer: str

class FlashcardResponse(BaseModel):
    topic: str
    num_cards: int
    flashcards: list[FlashcardItem]

@app.get("/")
def welcome():
    return {
        "message": "welcome to the API, this is a multi function API",
    "endpoints": {
        "POST /summarize": "Summarize text in short/medium/long length",
        "POST /analyze": "Analyze sentiment of text",
        "POST /flashcards": "Generate flashcards on a topic"
    }
}

@app.post("/summarize")
def summarize(item: SummarizeRequest):
    try:
        if len(item.text) < 10:
            raise HTTPException(status_code=400, detail="Text is too short")
        if len(item.text) > 1000:
            raise HTTPException(status_code=400, detail="Text is too long")

        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that summarizes text."},
                {"role": "user", "content": f"Summarize the following text: {item.text} in {item.length} length"}
            ]
        )
        content = response.choices[0].message.content
        return SummarizeResponse(summary=content, length=item.length)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze")
def analyze(item: AnalyzeRequest):
    try:
        if len(item.text) < 10:
            raise HTTPException(status_code=400, detail="Text is too short")
        if len(item.text) > 1000:
            raise HTTPException(status_code=400, detail="Text is too long")

        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that analyzes text."},
                {"role": "user", "content": f"so analyze the following text: {item.text} and return sentiment[positive, negative, neutral] and confidence score [0.0-1.0] , Return ONLY a JSON object with 'sentiment' and 'confidence' fields. No extra text, no markdown."}
            ]
        )
        content = response.choices[0].message.content
        parsed = json.loads(content)
        return AnalyzeResponse(text=item.text, sentiment=parsed["sentiment"], confidence=parsed["confidence"])
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/flashcards")
def flashcards(request: FlashcardRequest):
    try:
        topic = request.topic
        num_cards = request.num_cards
        if len(request.topic) < 5:
            raise HTTPException(status_code=400, detail="Text is too short")
        if len(request.topic) > 1000:
            raise HTTPException(status_code=400, detail="Text is too long")

        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that creates flashcards."},
                {"role": "user", "content": f"Generate {num_cards} flashcards on the topic: {topic}, Each flashcard has a question and answer field, and make sure its in a json format like this: {{'question': 'question', 'answer': 'answer'}} Return ONLY a JSON array of {num_cards} objects. Each object must have 'question' and 'answer' fields. No extra text, no markdown."}
            ]
        )
        content = response.choices[0].message.content
        parsed_flashcards = json.loads(content)
        return FlashcardResponse(topic=flashcards.topic, num_cards=flashcards.num_cards, flashcards=parsed_flashcards)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    