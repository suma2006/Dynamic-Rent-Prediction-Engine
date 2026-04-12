# Assignment 4: PropTech Startup – Rent Prediction Pipeline

## Live Streamlit App (Hugging Face Space)
The deployed Streamlit application is available at:
https://your-huggingface-space-url

---

## Project Overview
This project implements a Dynamic House Rent Prediction Engine for four cities: Mumbai, Pune, Delhi, and Hisar. The objective is to compare different hyperparameter optimization strategies, track experiments, build a user-facing Streamlit dashboard, containerize the application using Docker, and deploy it using Hugging Face Spaces.

The pipeline includes data preprocessing, model optimization using Grid Search, Random Search, and Bayesian Optimization, experiment tracking using trackio, a Streamlit-based prediction interface, Docker containerization, and cloud deployment.

---

## Folder Structure

Assignment_4/
├── README.md  
├── requirements.txt  
├── train.ipynb  
├── app.py  
├── Dockerfile  
├── models/  
│   └── best_rf_model.pkl  
├── plots/  
│   ├── trials_vs_error.png  
│   └── optuna_hyperparameter_space.png  
├── Dataset/  
└── screenshots/  
    ├── trackio_dashboard.png  
    ├── docker_build.png  
    ├── docker_ps.png  
    └── streamlit_working.png  

---

## Task 1: Model Training and Optimization
The model training and optimization process is implemented in `train.ipynb`. The dataset is preprocessed using label encoding for categorical features. Three hyperparameter optimization techniques are compared: Grid Search, Random Search, and Bayesian Optimization using Optuna. All experiments are tracked using trackio.

The best model is selected based on cross-validation performance. The final model is trained on the full training dataset and evaluated on the test dataset using Mean Absolute Error (MAE). The trained model and encoders are saved in the `models/` folder, and optimization comparison plots are saved in the `plots/` folder.

---

## Task 2: Streamlit Web Application
The Streamlit application is implemented in `app.py`. The app takes user inputs for property details, applies the required preprocessing using saved encoders, loads the trained model, and predicts the house rent. The prediction result is displayed using the Streamlit interface.

The application can be run locally using:

streamlit run app.py

---

## Task 3: Docker Containerization
The application is containerized using Docker. The Dockerfile installs dependencies, copies project files, and runs the Streamlit application. The container exposes port 8501 to access the application locally.

To build the Docker image:

docker build -t rent-app .

To run the Docker container:

docker run -p 8501:8501 rent-app

The application can then be accessed at:

http://localhost:8501

Screenshots of Docker build, running container, and Streamlit UI are provided in the `screenshots/` folder.

---

## Task 4: Hugging Face Deployment
The Streamlit application is deployed using Hugging Face Spaces with Docker support. The platform builds the Docker container and provides a publicly accessible URL for the application. The deployment link is provided at the top of this README.

---

## Requirements
The project requires Python libraries including streamlit, scikit-learn, pandas, numpy, optuna, and trackio. All dependencies are listed in `requirements.txt`.

Install dependencies using:

pip install -r requirements.txt
```