from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import pandas as pd
import shutil
import os
import eda_engine
import ml_engine

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static and Templates
app.mount("/static", StaticFiles(directory="static"), name="static")

UPLOAD_DIR = "uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# Global variable to store current dataset path (simplified for this tutorial project)
current_file_path = None

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("templates/index.html", "r") as f:
        return f.read()

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global current_file_path
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    current_file_path = file_path
    
    # Trigger basic EDA automatically
    report = eda_engine.perform_eda(file_path)
    return {"message": "File uploaded successfully", "filename": file.filename, "eda": report}

@app.post("/train")
async def train(
    target_column: str = Form(...),
    problem_type: str = Form(...),
    selected_model: str = Form(...)
):
    global current_file_path
    if not current_file_path:
        raise HTTPException(status_code=400, detail="No file uploaded yet.")
        
    try:
        df = pd.read_csv(current_file_path)
        
        # Preprocess
        X_train, X_test, y_train, y_test, feature_names = ml_engine.preprocess_data(
            df, target_column, problem_type
        )
        
        # Train
        model, metrics = ml_engine.train_model(
            X_train, y_train, X_test, y_test, selected_model, problem_type
        )
        
        # Feature Importance (if applicable)
        feat_importance = ml_engine.get_feature_importance(model, feature_names)
        
        return {
            "metrics": metrics,
            "feature_importance": feat_importance,
            "status": "Success"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
