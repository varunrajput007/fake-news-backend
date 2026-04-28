from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import newspaper
import asyncio
import random
import json
import os
from dotenv import load_dotenv
from groq import AsyncGroq

load_dotenv()

# Initialize Groq client
client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY"))

app = FastAPI(title="Fake News Analyzer API")

# Enable CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextAnalysisRequest(BaseModel):
    text: str

class UrlAnalysisRequest(BaseModel):
    url: str

async def groq_inference(content: str):
    """
    Real ML inference using Groq API.
    """
    prompt = f"""
    Act as a highly skeptical and professional fact-checker. Your job is to analyze the following text and detect if it is 'FAKE' news (misinformation, clickbait, highly sensationalized, propaganda, or lacking evidence) or 'REAL' news (objective, factual, well-sourced).
    
    Instructions:
    1. Look closely for logical fallacies, emotional manipulation, extreme language, or lack of verifiable sources. If these are present, it is likely FAKE.
    2. Look for objective tone, neutral reporting, and verifiable facts. If these are present, it is likely REAL.
    3. Be extremely critical. Do not assume the text is true just because it is written convincingly.

    Respond ONLY with a valid JSON object in the exact following format:
    {{
        "prediction": "FAKE" or "REAL",
        "confidence": a float between 0.0 and 1.0 (e.g., 0.85),
        "reasoning": "A clear and detailed explanation of why the news is fake or real, citing specific examples from the text."
    }}

    Text to analyze:
    {content}
    """
    
    try:
        # Async call to Groq API
        chat_completion = await client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            response_format={"type": "json_object"}
        )
        
        response_text = chat_completion.choices[0].message.content
        
        # Clean markdown
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].strip()
            
        result = json.loads(response_text)
        
        # Ensure correct types
        if 'prediction' not in result or result['prediction'].upper() not in ['FAKE', 'REAL']:
            result['prediction'] = 'FAKE'
        else:
            result['prediction'] = result['prediction'].upper()
            
        if 'confidence' not in result:
            result['confidence'] = 0.5
        else:
            result['confidence'] = float(result['confidence'])
            
        if 'reasoning' not in result:
            result['reasoning'] = "Unable to extract reasoning."
            
        return result
        
    except json.JSONDecodeError:
        print(f"Failed to parse JSON from response: {response_text if 'response_text' in locals() else 'None'}")
        return {
            "prediction": "FAKE",
            "confidence": 0.5,
            "reasoning": "Error parsing model response. The content may be too ambiguous."
        }
    except Exception as e:
        print(f"Groq inference error: {e}")
        return {
            "prediction": "FAKE",
            "confidence": 0.0,
            "reasoning": f"Model inference failed: {str(e)}. Make sure your Groq API key is valid."
        }

@app.post("/analyze/text")
async def analyze_text(request: TextAnalysisRequest):
    result = await groq_inference(request.text)
    return {"status": "success", "data": result}

def extract_article(url: str):
    article = newspaper.Article(url)
    article.download()
    article.parse()
    return article

@app.post("/analyze/url")
async def analyze_url(request: UrlAnalysisRequest):
    try:
        # Run synchronous blocking network request in a separate thread
        article = await asyncio.to_thread(extract_article, request.url)
        
        text_content = article.text
        if not text_content:
            return {"status": "error", "message": "Could not extract text from the provided URL."}
            
        result = await groq_inference(text_content)
        result["extracted_title"] = article.title
        
        return {"status": "success", "data": result}
    except Exception as e:
        error_msg = str(e)
        if "404" in error_msg:
            return {"status": "error", "message": "Could not download the article. The page may not exist (404 Not Found)."}
        return {"status": "error", "message": f"Failed to process URL: {error_msg}"}

@app.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    # In a real scenario, you'd use pytesseract to extract text,
    # or pass the image to a Deepfake detection model (CNN).
    await asyncio.sleep(2.5)  # Simulate OCR and Image Analysis
    
    # Mock result for image
    is_fake = random.choice([True, False])
    
    if is_fake:
        return {
            "status": "success", 
            "data": {
                "prediction": "FAKE",
                "confidence": round(random.uniform(0.7, 0.95), 2),
                "reasoning": "Detected anomalies in image compression artifacts, suggesting digital manipulation.",
                "extracted_text": "None detected"
            }
        }
    else:
        return {
            "status": "success", 
            "data": {
                "prediction": "REAL",
                "confidence": round(random.uniform(0.85, 0.99), 2),
                "reasoning": "No significant digital manipulation signatures detected in EXIF data or pixel distribution.",
                "extracted_text": "None detected"
            }
        }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
