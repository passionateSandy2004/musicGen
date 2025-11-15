"""
FastAPI endpoint for MusicGen music generation.
Clients can request music generation with prompt and duration.

Deployment-ready for RunPod GPU instances.
"""

import torch
import soundfile as sf
import io
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoProcessor, MusicgenForConditionalGeneration
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Environment variables with defaults
MODEL_NAME = os.getenv("MODEL_NAME", "facebook/musicgen-small")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
MAX_DURATION = float(os.getenv("MAX_DURATION", "60.0"))
MIN_DURATION = float(os.getenv("MIN_DURATION", "1.0"))

# Global variables for model and processor
model = None
processor = None
device = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup
    global model, processor, device
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    logger.info(f"Starting MusicGen API")
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Device: {device}")
    logger.info(f"PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version: {torch.version.cuda}")
    
    try:
        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("Cleared CUDA cache")
        
        # Load processor (lightweight)
        logger.info(f"Loading processor for {MODEL_NAME}...")
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        
        # Load model with memory optimizations
        logger.info(f"Loading model {MODEL_NAME} with memory optimizations...")
        model = MusicgenForConditionalGeneration.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            device_map="auto" if device == "cuda" else None
        )
        
        # If device_map wasn't used, move to device manually
        if device == "cuda" and not hasattr(model, "hf_device_map"):
            model = model.to(device)
        
        # Set to eval mode for inference
        model.eval()
        
        logger.info("Model loaded successfully!")
        
        # Log memory usage if CUDA
        if torch.cuda.is_available():
            logger.info(f"CUDA memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            logger.info(f"CUDA memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
            
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise
    
    yield
    
    # Shutdown (cleanup if needed)
    logger.info("Shutting down...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="MusicGen API",
    description="Generate music from text prompts using Facebook's MusicGen model",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware for web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MusicRequest(BaseModel):
    prompt: str = Field(..., description="Text description of the music to generate", min_length=1, max_length=500)
    duration: float = Field(
        default=10.0, 
        ge=MIN_DURATION, 
        le=MAX_DURATION, 
        description=f"Duration in seconds ({MIN_DURATION}-{MAX_DURATION})"
    )


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "online",
        "model": MODEL_NAME,
        "device": device,
        "model_loaded": model is not None,
        "processor_loaded": processor is not None
    }


@app.get("/health")
async def health_check():
    """Detailed health check endpoint."""
    health_status = {
        "status": "healthy" if (model is not None and processor is not None) else "unhealthy",
        "model": MODEL_NAME,
        "device": device,
        "model_loaded": model is not None,
        "processor_loaded": processor is not None,
    }
    
    if torch.cuda.is_available():
        health_status["cuda"] = {
            "available": True,
            "device_name": torch.cuda.get_device_name(0),
            "memory_allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 2),
            "memory_reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 2),
        }
    
    status_code = 200 if health_status["status"] == "healthy" else 503
    return health_status


@app.post("/generate")
async def generate_music(request: MusicRequest):
    """
    Generate music from a text prompt.
    
    Args:
        request: MusicRequest containing prompt and duration
    
    Returns:
        Audio file (WAV format) as binary response
    """
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        logger.info(f"Generating music: prompt='{request.prompt}', duration={request.duration}s")
        
        # Calculate max_new_tokens based on duration (heuristic: ~50 tokens per second)
        max_new_tokens = int(50 * request.duration)
        
        # Prepare inputs
        inputs = processor(text=[request.prompt], return_tensors="pt")
        for k, v in inputs.items():
            inputs[k] = v.to(device)
        
        # Generate audio
        logger.info("Generating audio tokens...")
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
        
        # Clear cache after generation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Convert to waveform
        waveform = generated[0].detach().cpu()  # [channels, time]
        sampling_rate = model.config.audio_encoder.sampling_rate
        
        # Convert to float32 for soundfile (it doesn't support float16)
        waveform_np = waveform.T.numpy().astype('float32')
        
        # Save to in-memory buffer
        buffer = io.BytesIO()
        sf.write(buffer, waveform_np, samplerate=sampling_rate, format='WAV')
        buffer.seek(0)
        
        logger.info(f"Audio generated successfully! Duration: {waveform.shape[-1] / sampling_rate:.2f}s")
        
        # Return audio file
        return Response(
            content=buffer.read(),
            media_type="audio/wav",
            headers={
                "Content-Disposition": f"attachment; filename=generated_music.wav"
            }
        )
        
    except Exception as e:
        logger.error(f"Error generating music: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating music: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host=API_HOST, 
        port=API_PORT,
        log_level="info",
        access_log=True
    )

