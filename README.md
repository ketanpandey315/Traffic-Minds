# 🚦 Traffic Minds

### AI-Powered Traffic Risk Detection and Monitoring System

Traffic Minds is an intelligent traffic monitoring system
that uses computer vision, deep learning, and multi-object
tracking to identify potentially dangerous traffic situations.

The system processes traffic videos, detects vehicles,
tracks their movement, estimates traffic parameters, and
classifies potential risks through an interactive dashboard.

## ✨ Key Features

- AI-powered vehicle detection using YOLO26
- Multi-object tracking using ByteTrack
- Unique vehicle tracking IDs
- Vehicle speed estimation
- Inter-vehicle distance estimation
- Vehicle trajectory analysis
- Traffic risk classification
- Live annotated video monitoring
- Uploaded video analysis
- Interactive risk analytics
- Automated traffic analysis reports
- Responsive React dashboard
- FastAPI backend integration

## 🧠 System Architecture

```mermaid
flowchart TD
    A[Traffic Video Input] --> B[Frame Extraction]
    B --> C[Vehicle Detection - YOLO26]
    C --> D[Multi-Object Tracking - ByteTrack]
    D --> E[Trajectory Extraction]
    E --> F[Traffic Parameter Estimation]
    F --> G[Risk Assessment]
    G --> H[Risk Classification]
    H --> I[FastAPI Backend]
    I --> J[React Dashboard]
    J --> K[Live Monitoring]
    J --> L[Risk Analytics]
    J --> M[Traffic Reports]
```

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python, JavaScript |
| Object Detection | Ultralytics YOLO26 |
| Object Tracking | ByteTrack |
| Deep Learning | PyTorch |
| Video Processing | OpenCV |
| Numerical Computation | NumPy |
| Backend | FastAPI |
| API Server | Uvicorn |
| Frontend | React.js |
| Build Tool | Vite |
| Data Visualization | Recharts |
| API Communication | Axios |
| Icons | Lucide React |

## 📁 Project Structure

```text
Traffic-Minds/
├── backend/
│   ├── api.py
│   └── processor.py
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
├── models/
│   └── README.md
├── output/
├── videos/
├── main.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## ⚙️ Prerequisites

The project was developed using:

- Python 3.14.6
- Node.js 24.14.0
- npm 11.9.0
- Git

A dedicated GPU is optional but recommended for faster
video processing.

## 🚀 Installation Guide

### Step 1: Clone the Repository

```powershell
git clone https://github.com/ketanpandey315/Traffic-Minds.git
cd Traffic-Minds
```

### Step 2: Create a Python Virtual Environment

```powershell
python -m venv venv
```

### Step 3: Install Python Dependencies

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Download YOLO Model

```powershell
.\venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('models/yolo26m.pt')"
```

The required model should be available at:

```text
models/yolo26m.pt
```

An internet connection is required for the initial download.

### Step 5: Install Frontend Dependencies

```powershell
cd frontend
npm.cmd install
cd ..
```

## ▶️ Running the Application

Open two separate terminals in VS Code.

### Terminal 1: Start Backend

From the project root directory:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Backend API:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

### Terminal 2: Start Frontend

```powershell
cd frontend
npm.cmd run dev
```

Open the dashboard in your browser:

http://localhost:5173

## 📊 Dashboard Modules

| Module | Description |
|--------|-------------|
| Overview | Overall traffic monitoring summary |
| Live Monitor | Annotated video monitoring during processing |
| Video Analysis | Upload and analyze traffic videos |
| Risk Analytics | Visualize traffic risk statistics |
| Reports | Review generated traffic analysis results |

## 🚨 Risk Classification

| Risk Level | Description |
|------------|-------------|
| 🟢 Low | Normal traffic conditions |
| 🟡 Medium | Potentially unsafe vehicle interactions |
| 🔴 High | Dangerous vehicle proximity or interactions |

Risk classifications are based on the implemented
traffic analysis logic.

## ⚠️ Current Limitations

- Processing speed depends on available hardware.
- CPU-based inference may be slower than GPU inference.
- Speed and distance estimates depend on camera perspective
  and calibration assumptions.
- Detection accuracy depends on video quality, lighting,
  and vehicle visibility.
- Live monitoring currently processes uploaded videos
  rather than direct CCTV or RTSP streams.
- The system is a research prototype and is not intended
  to replace certified traffic safety systems.

## 🔮 Future Scope

- Real-time CCTV and RTSP integration
- Accident prediction using temporal deep learning
- Camera calibration for improved distance estimation
- Multi-camera traffic monitoring
- Automated emergency alerts
- Cloud-based deployment
- Integration with intelligent transportation systems

## 👨‍💻 Project Development

**Ketan Pandey**

Traffic Minds enhancements:

- FastAPI backend integration
- React-based interactive dashboard
- Live video monitoring
- Traffic risk visualization
- Video analysis and reporting interface

## 🙏 Acknowledgements

This project builds upon the original TrafficVision-AI
repository developed by kiran0198.

Original repository:
https://github.com/kiran0198/TrafficVision-AI

Special acknowledgement to the open-source communities
behind Ultralytics, PyTorch, OpenCV, FastAPI, and React.

## 📜 License

The original TrafficVision-AI source code is distributed
under the MIT License.

The original copyright and license notice are retained
in the LICENSE file.

Third-party libraries and model weights remain subject
to their respective licensing terms.