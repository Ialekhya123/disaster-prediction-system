# AI-Based Disaster Prediction and Management System

A comprehensive Streamlit dashboard for real-time disaster prediction and management using machine learning models.

## Features

- **Multi-Disaster Support**: Predictions for Flood, Earthquake, Cyclone, Landslide, and Wildfire
- **Machine Learning Models**: Random Forest classifiers trained on synthetic disaster data
- **Real-time Risk Assessment**: Get instant predictions with confidence scores
- **Alert Management System**: Track and manage disaster alerts with acknowledgment features
- **Emergency Contacts**: Quick access to emergency service numbers
- **Resource Request Management**: Submit and manage resource requests for disaster response
- **Analytics Dashboard**: Feature importance analysis and historical trend visualization
- **Professional UI**: Enterprise-grade card-based layout with clean design

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd "Workshop Project"
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit application:
```bash
streamlit run app.py
```

The dashboard will open in your default web browser at `http://localhost:8501`

## Project Structure

```
Workshop Project/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
└── .gitignore           # Git ignore file
```

## Features Overview

### 1. Predictions Page
- Select disaster type and enter environmental parameters
- Get real-time predictions with risk level assessment
- View feature importance and historical trends
- Access emergency response recommendations

### 2. Alert Center
- View all generated alerts
- Filter by risk level, status, or disaster type
- Acknowledge or delete alerts
- View detailed alert information

### 3. Emergency Contacts
- Access categorized emergency service numbers
- Disaster-specific contact information
- Support service contacts

### 4. Resource Requests
- Submit resource requests for disaster response
- Track request status (Pending/Approved/Rejected)
- Filter and manage requests
- Quick request option from predictions page

## Technologies Used

- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning models
- **Pandas**: Data manipulation
- **NumPy**: Numerical computations
- **Plotly**: Interactive visualizations

## Model Information

- **Algorithm**: Random Forest Classifier
- **Training Data**: 5000 synthetic samples per disaster type
- **Features**: Disaster-specific environmental parameters
- **Metrics**: Accuracy, Precision, Recall, F1-Score displayed

## License

This project is for educational and demonstration purposes.

## Author

AI-Based Disaster Prediction and Management System
Developed for Workshop Project
