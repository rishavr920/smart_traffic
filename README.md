# 🚦 Smart Traffic Flow Optimization

An advanced, full-stack AI-powered traffic management system that utilizes **YOLOv8** (You Only Look Once) for real-time object detection to analyze traffic and dynamically optimize intersection signal timings.

## ✨ Features

### Core Functionality
- **Real-time Vehicle Detection**: Leverages the cutting-edge YOLOv8 computer vision model to detect cars, trucks, motorcycles, buses, and bicycles.
- **Dynamic Signal Timing**: Algorithmically optimizes traffic light green-times based on real-time vehicle counts and categorical vehicle weights.
- **Multi-Lane Processing**: Simultaneous video processing of up to 4 intersection lanes.
- **Live Camera Feeds**: Continuously updates the dashboard with real-time annotated frame snapshots.
- **Historical Analysis**: Stores detailed records and visual snapshots of every analysis iteration for historical review.

### Modern Architecture
- **Backend (FastAPI)**: High-performance, asynchronous Python backend handling heavy AI inference and RESTful API delivery.
- **Frontend (React.js)**: Fast, modern, and responsive user interface built with Vite and Tailwind CSS.
- **Single-Command Startup**: Fully automated build and boot process seamlessly binding both backend and frontend.

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+ 
- Node.js & npm (for React frontend)
- 4GB+ RAM recommended

### Quick Start (Single Command)

We have created a wrapper script that handles the entire installation and startup sequence for you.

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/Smart-Traffic-Flow-Optimization.git
   cd Smart-Traffic-Flow-Optimization
   ```

2. **Create and activate a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Start the application**
   ```bash
   chmod +x start.sh
   ./start.sh
   ```

The script will automatically install all Python dependencies, build the React frontend, and start the FastAPI server on **port 5001**.
You can now access the application at: [http://localhost:5001](http://localhost:5001)

---

## 📱 Usage Guide

1. **Upload Video Feeds**: Click on the upload buttons for Lanes 1 through 4 to provide traffic footage (MP4, AVI, MOV). You must upload at least one video.
2. **Configure Analysis**: Set the interval between frame captures and the maximum number of iterations you want the AI to run.
3. **Start Optimization**: Hit `Start`. The system will begin processing the footage asynchronously.
4. **Monitor Live Dashboard**:
   - The **Live Camera Feeds** section will show you the real-time AI annotations happening inside the intersection.
   - The **Results History** section will stack up data cards containing the exact vehicle counts, assigned green light durations, and a visual snapshot of the specific iteration.

---

## 🏗️ Technical Architecture

### Backend: FastAPI
- **Route Handlers**: Replaced legacy Flask templates with async API endpoints.
- **YOLOv8 Engine**: Running on a dedicated background thread to prevent blocking the async event loop.
- **Static Mounting**: The backend directly mounts the `/frontend/dist` directory to serve the production-ready React application without CORS issues.

### Frontend: React + Tailwind CSS
- **Vite Bundler**: Highly optimized development and build pipeline.
- **Polling Hooks**: React `useEffect` hooks poll the `/analysis_status` and `/results_history` endpoints to seamlessly update the UI state.
- **Styling**: Tailwind CSS utility classes used for clean, maintainable styling.

## ⚖️ Vehicle Priority Weights
The signal optimization algorithm uses weighted scoring to prioritize larger/slower vehicles appropriately:
- **Cars**: 1.0x (baseline)
- **Trucks**: 2.0x (requires more time to clear intersection)
- **Buses**: 2.5x (highest priority)
- **Motorcycles**: 0.5x (faster movement)
- **Bicycles**: 0.3x (minimal impact)

---

## 🔒 Security & Data
- Uploaded videos are heavily validated and sanitized.
- The `uploads/`, `results/`, and `static_results/` directories are completely ephemeral and ignored by version control. The backend strictly controls access to these paths.

## 📄 License
This project is provided as-is for educational and research purposes.
