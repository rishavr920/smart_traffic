# -------------------------
# FastAPI Routes
# -------------------------
from fastapi import Request, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
import re

def secure_filename(filename: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_.-]', '_', filename)

@app.get("/test_images")
async def test_images():
    """Generate test images to verify image processing and serving"""
    try:
        logger.info("Generating test images...")
        for i in range(4):
            test_frame = create_test_frame_with_annotations(i)
            lane_path = Path(config.RESULTS_FOLDER) / f"lane{i+1}.jpg"
            static_lane_path = Path(config.STATIC_RESULTS_FOLDER) / f"lane{i+1}.jpg"
            cv2.imwrite(str(lane_path), test_frame)
            cv2.imwrite(str(static_lane_path), test_frame)
            
            orig_frame = np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
            orig_frame[:] = (100, 150, 200)
            cv2.putText(orig_frame, f"ORIGINAL LANE {i+1}", (50, config.FRAME_HEIGHT//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            orig_path = Path(config.RESULTS_FOLDER) / f"lane{i+1}_orig.jpg"
            static_orig_path = Path(config.STATIC_RESULTS_FOLDER) / f"lane{i+1}_orig.jpg"
            cv2.imwrite(str(orig_path), orig_frame)
            cv2.imwrite(str(static_orig_path), orig_frame)
        logger.info("Test images generated successfully")
        return {
            "success": True,
            "message": "Test images generated for all 4 lanes",
            "files_created": 8
        }
    except Exception as e:
        logger.error(f"Error generating test images: {e}")
        return JSONResponse(status_code=500, content={
            "success": False,
            "message": f"Failed to generate test images: {str(e)}"
        })

@app.post("/upload_videos")
async def upload_videos(request: Request):
    """Handle video uploads with enhanced validation and error handling"""
    try:
        system_state.video_paths = []
        uploaded_count = 0
        errors = []
        video_mapping = {
            'video-tl': 'lane1.mp4',
            'video-tr': 'lane2.mp4',
            'video-bl': 'lane3.mp4',
            'video-br': 'lane4.mp4'
        }
        form = await request.form()
        for video_id, filename in video_mapping.items():
            if video_id in form:
                file_obj = form[video_id]
                if not hasattr(file_obj, "filename") or not file_obj.filename:
                    continue
                try:
                    secure_name = secure_filename(filename)
                    file_path = Path(config.UPLOAD_FOLDER) / secure_name
                    contents = await file_obj.read()
                    with open(file_path, "wb") as f:
                        f.write(contents)
                    
                    test_cap = safe_video_capture(str(file_path))
                    if test_cap is None:
                        errors.append(f"{video_id}: Uploaded file is not a valid video")
                        file_path.unlink(missing_ok=True)
                        continue
                    test_cap.release()
                    
                    system_state.video_paths.append(str(file_path))
                    uploaded_count += 1
                    logger.info(f"Successfully uploaded: {video_id} -> {secure_name}")
                except Exception as e:
                    error_msg = f"{video_id}: Upload failed - {str(e)}"
                    errors.append(error_msg)
                    logger.error(error_msg)
        
        if uploaded_count == 0:
            return JSONResponse(status_code=400, content={
                "success": False, 
                "message": "No videos were successfully uploaded",
                "errors": errors
            })
        
        response_data = {
            "success": True,
            "message": f"Successfully uploaded {uploaded_count} video(s)",
            "uploaded_count": uploaded_count,
            "video_paths": system_state.video_paths
        }
        if errors:
            response_data["warnings"] = errors
        return response_data
    except Exception as e:
        logger.error(f"Critical error in video upload: {e}")
        return JSONResponse(status_code=500, content={
            "success": False, 
            "message": f"Server error during upload: {str(e)}"
        })

@app.post("/start_analysis")
async def start_analysis(request: Request):
    """Start video analysis with enhanced controls"""
    try:
        if system_state.analysis_running:
            return JSONResponse(status_code=400, content={
                "success": False, 
                "message": "Analysis is already running"
            })
        if not system_state.video_paths:
            return JSONResponse(status_code=400, content={
                "success": False, 
                "message": "No videos uploaded. Please upload videos first."
            })
        
        try:
            data = await request.json()
        except:
            data = {}
        interval = data.get('interval', config.ANALYSIS_INTERVAL)
        max_iterations = data.get('max_iterations', config.MAX_ITERATIONS)
        
        if not (1 <= interval <= 60):
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "Interval must be between 1 and 60 seconds"
            })
        if not (1 <= max_iterations <= 100):
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "Max iterations must be between 1 and 100"
            })
        
        system_state.stop_thread = False
        system_state.latest_result = {}
        system_state.results_history = []
        
        analysis_thread = threading.Thread(
            target=analyze_videos, 
            args=(interval, max_iterations),
            daemon=True
        )
        system_state.analysis_thread = analysis_thread
        analysis_thread.start()
        
        logger.info(f"Analysis started with {len(system_state.video_paths)} videos, "
                   f"{interval}s interval, {max_iterations} max iterations")
        return {
            "success": True,
            "message": f"Analysis started with {len(system_state.video_paths)} video(s)",
            "config": {
                "interval": interval,
                "max_iterations": max_iterations,
                "video_count": len(system_state.video_paths)
            }
        }
    except Exception as e:
        logger.error(f"Error starting analysis: {e}")
        return JSONResponse(status_code=500, content={
            "success": False,
            "message": f"Failed to start analysis: {str(e)}"
        })

@app.post("/stop_analysis")
async def stop_analysis():
    """Stop video analysis"""
    try:
        system_state.stop_thread = True
        if system_state.analysis_thread and system_state.analysis_thread.is_alive():
            system_state.analysis_thread.join(timeout=5.0)
        logger.info("Analysis stopped by user request")
        return {
            "success": True, 
            "message": "Analysis stopped successfully"
        }
    except Exception as e:
        logger.error(f"Error stopping analysis: {e}")
        return JSONResponse(status_code=500, content={
            "success": False,
            "message": f"Error stopping analysis: {str(e)}"
        })

@app.get("/analysis_status")
async def analysis_status():
    """Get comprehensive analysis status"""
    try:
        return {
            "running": system_state.analysis_running,
            "videos_loaded": len(system_state.video_paths),
            "has_results": bool(system_state.latest_result),
            "results_count": len(system_state.results_history),
            "last_update": system_state.latest_result.get("timestamp"),
            "current_iteration": system_state.latest_result.get("iteration", 0)
        }
    except Exception as e:
        logger.error(f"Error getting analysis status: {e}")
        return JSONResponse(status_code=500, content={"error": "Failed to get status"})

@app.get("/latest_data")
async def latest_data():
    """Get latest analysis results with error handling"""
    try:
        return system_state.latest_result
    except Exception as e:
        logger.error(f"Error getting latest data: {e}")
        return JSONResponse(status_code=500, content={"error": "Failed to get latest data"})

@app.get("/results_history")
async def results_history():
    """Get analysis results history"""
    try:
        return {
            "history": system_state.results_history,
            "total_count": len(system_state.results_history)
        }
    except Exception as e:
        logger.error(f"Error getting results history: {e}")
        return JSONResponse(status_code=500, content={"error": "Failed to get history"})

@app.get("/static_results/{filename}")
async def static_results(filename: str):
    """Serve analysis result images with better error handling."""
    try:
        secure_name = secure_filename(filename)
        search_folders = [config.STATIC_RESULTS_FOLDER, config.RESULTS_FOLDER]
        for folder in search_folders:
            file_path = Path(folder) / secure_name
            if file_path.exists() and file_path.is_file() and file_path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                try:
                    headers = {
                        'Cache-Control': 'no-store, no-cache, must-revalidate, max-age=0',
                        'Pragma': 'no-cache',
                        'Expires': '0'
                    }
                    return FileResponse(str(file_path), media_type="image/jpeg", headers=headers)
                except Exception as e:
                    logger.error(f"FileResponse failed for {file_path}: {e}")
                    break
        existing = []
        for folder in search_folders:
            existing.extend([p.name for p in Path(folder).glob('lane*_orig.jpg')])
            existing.extend([p.name for p in Path(folder).glob('lane*.jpg')])
        return JSONResponse(status_code=404, content={"error": "Image not found", "requested": secure_name, "available": existing})
    except Exception as e:
        logger.error(f"Error serving image {filename}: {e}")
        return JSONResponse(status_code=500, content={"error": "Failed to serve image"})

@app.get("/config")
async def get_configuration():
    return {
        "model": config.YOLO_MODEL,
        "target_classes": config.TARGET_CLASSES,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,
        "iou_threshold": config.IOU_THRESHOLD,
        "frame_width": config.FRAME_WIDTH,
        "frame_height": config.FRAME_HEIGHT,
        "analysis_interval": config.ANALYSIS_INTERVAL,
        "max_iterations": config.MAX_ITERATIONS,
        "min_green_time": config.MIN_GREEN_TIME,
        "max_green_time": config.MAX_GREEN_TIME,
        "default_cycle_time": config.DEFAULT_CYCLE_TIME
    }

@app.post("/config")
async def update_configuration(request: Request):
    try:
        if system_state.analysis_running:
            return JSONResponse(status_code=400, content={
                "success": False,
                "message": "Cannot update config while analysis is running"
            })
        data = await request.json()
        updated_fields = []
        if "confidence_threshold" in data:
            new_val = float(data["confidence_threshold"])
            if 0.1 <= new_val <= 1.0:
                config.CONFIDENCE_THRESHOLD = new_val
                updated_fields.append("confidence_threshold")
        if "iou_threshold" in data:
            new_val = float(data["iou_threshold"])
            if 0.1 <= new_val <= 1.0:
                config.IOU_THRESHOLD = new_val
                updated_fields.append("iou_threshold")
        if "analysis_interval" in data:
            new_val = int(data["analysis_interval"])
            if 1 <= new_val <= 60:
                config.ANALYSIS_INTERVAL = new_val
                updated_fields.append("analysis_interval")
        if "max_iterations" in data:
            new_val = int(data["max_iterations"])
            if 1 <= new_val <= 100:
                config.MAX_ITERATIONS = new_val
                updated_fields.append("max_iterations")
        return {
            "success": True,
            "message": f"Updated: {', '.join(updated_fields)}",
            "updated_fields": updated_fields
        }
    except Exception as e:
        logger.error(f"Error in configuration endpoint: {e}")
        return JSONResponse(status_code=500, content={"error": "Configuration error"})

@app.post("/reset")
async def reset_system(request: Request):
    try:
        system_state.stop_thread = True
        if system_state.analysis_thread and system_state.analysis_thread.is_alive():
            system_state.analysis_thread.join(timeout=5.0)
        system_state.reset()
        
        try:
            data = await request.json()
            clear_files = data.get("clear_files", False)
        except:
            clear_files = False
            
        if clear_files:
            for folder in [config.UPLOAD_FOLDER, config.RESULTS_FOLDER, config.STATIC_RESULTS_FOLDER]:
                folder_path = Path(folder)
                if folder_path.exists():
                    for file_path in folder_path.glob("*"):
                        if file_path.is_file():
                            file_path.unlink()
        logger.info("System reset completed")
        return {
            "success": True,
            "message": "System reset successfully",
            "files_cleared": clear_files
        }
    except Exception as e:
        logger.error(f"Error resetting system: {e}")
        return JSONResponse(status_code=500, content={
            "success": False,
            "message": f"Reset failed: {str(e)}"
        })

@app.get("/health")
async def health():
    try:
        health_status = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "components": {
                "model_loaded": model is not None,
                "upload_folder": Path(config.UPLOAD_FOLDER).exists(),
                "results_folder": Path(config.RESULTS_FOLDER).exists(),
                "static_results_folder": Path(config.STATIC_RESULTS_FOLDER).exists(),
                "analysis_running": system_state.analysis_running,
                "videos_loaded": len(system_state.video_paths)
            },
            "config": {
                "yolo_model": config.YOLO_MODEL,
                "target_classes": config.TARGET_CLASSES,
                "confidence_threshold": config.CONFIDENCE_THRESHOLD
            }
        }
        critical_components = ["model_loaded", "upload_folder", "results_folder"]
        if not all(health_status["components"][comp] for comp in critical_components):
            health_status["status"] = "unhealthy"
            return JSONResponse(status_code=503, content=health_status)
        return health_status
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(status_code=500, content={
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        })

# -------------------------
# Main application
# -------------------------
if __name__ == "__main__":
    import uvicorn
    try:
        logger.info("Starting Enhanced Traffic Management System...")
        logger.info(f"Upload folder: {Path(config.UPLOAD_FOLDER).absolute()}")
        logger.info(f"Results folder: {Path(config.RESULTS_FOLDER).absolute()}")
        logger.info(f"Static results folder: {Path(config.STATIC_RESULTS_FOLDER).absolute()}")
        logger.info(f"YOLO model: {config.YOLO_MODEL}")
        logger.info(f"Target classes: {config.TARGET_CLASSES}")
        
        # Run the FastAPI application
        uvicorn.run(app, host="0.0.0.0", port=5001)
        
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise
    finally:
        if system_state.analysis_running:
            system_state.stop_thread = True
            if system_state.analysis_thread:
                system_state.analysis_thread.join(timeout=10)
        logger.info("Application shutdown complete")
