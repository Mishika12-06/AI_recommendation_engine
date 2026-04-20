import os
import torch
import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI
from dotenv import load_dotenv
import google.generativeai as genai
from utils import Beha2Vec, predict_next_action, get_rl_recommendation, strategies

# Load Environment Variables
GEMINI_API_KEY="AIzaSyAiv9FcBnA9PUqggjcKIxG3W97ohviU7As"
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
llm_model = genai.GenerativeModel('gemini-1.5-flash')

app = FastAPI(title="AI Recommendation Engine - ELCRec")

# Global variables for RL (In real apps, save these to a file)
alpha = np.ones(4)
beta = np.ones(4)

# --- LOAD MODELS & DATA ---
print(" Loading models and data...")
with open('models/event_mapping.pkl', 'rb') as f:
    mapping = pickle.load(f)
    id_to_event = {i: name for i, name in enumerate(mapping)}

trajectories = pd.read_pickle('models/trajectories.pkl').head(1000)


# Mock Transition Matrix (Ideally load from a saved .npy file)
# For now, we'll create a simple one to avoid massive memory usage
vocab_size = len(mapping)
transition_matrix = np.random.rand(vocab_size + 1, vocab_size + 1) 

@app.get("/")

def home():
    return {"message": "AI Recommendation System is Running!"}

@app.get("/recommend/{user_id}")
async def recommend(user_id: str):
    global alpha, beta
    
    # 1. Search for User
    user_data = trajectories[trajectories['user_id_hashed'].str.contains(user_id, case=False, na=False)]
    
    if user_data.empty:
        user_row = trajectories.sample(1).iloc[0]
        actual_id = user_row['user_id_hashed']
    else:
        user_row = user_data.iloc[0]
        actual_id = user_row['user_id_hashed']

    # 2. Extract Cluster 
    
    cluster = getattr(user_row, 'intent_cluster', np.random.randint(0, 5))

    # 3. Get Last Event
    sequence = user_row['sequence']
    # Sequence list hai ya array, uske hisaab se last non-zero element lena
    valid_events = [e for e in sequence if e != 0]
    last_event_id = valid_events[-1] if valid_events else 0
    last_event_name = id_to_event.get(last_event_id, "page_view")

    # 4. FlowBoost: Predict Next Move
    next_move = predict_next_action(last_event_name, mapping, transition_matrix)

    # 5. ELCRec (RL): Get Strategy
    recommendation_text, strategy_idx = get_rl_recommendation(alpha, beta)

    # 6. LLM Integration
    prediction=next_move
    prompt = f"""
    You are an AI Shopping Assistant. 
    A user just viewed a promotion (event: {last_event_name}) and is likely to keep browsing (event: {prediction}).
    Your goal is to show them '{recommendation_text}'.
    
    Write a 1-line catchy notification for their phone.
    - NO technical words like 'scroll', '{last_event_name}', or '{prediction}'.
    - NO robotic phrases like 'next scroll'.
    - Use words like 'styles', 'deals', 'boutique', or 'faves'.
    - Maximum 10 words.
    """
    
    try:
        # Gemini Call
        response = llm_model.generate_content(prompt)
        ai_nudge = response.text.strip().replace('"', '') 
    except Exception as e:
        
        fallback_messages = {
            "Show 'Similar Products'": "Found something you'll love! Check out these similar styles.",
            "Push a '10% Discount Code'": "A little treat for you: Use 'SAVE10' at checkout!",
            "Show 'Best Sellers'": "See what everyone's talking about! Shop our best sellers.",
            "Show 'New Arrivals'": "Fresh styles just landed! Be the first to shop."
        }
        ai_nudge = fallback_messages.get(recommendation_text, "Check out our latest collection today!")
    return {
        "status": "success",
        "user_id": actual_id,
        "details": {
            "cluster": int(cluster),
            "last_action": last_event_name,
            "prediction": next_move
        },
        "output": {
            "recommendation": recommendation_text,
            "ai_nudge": ai_nudge
        }
    }