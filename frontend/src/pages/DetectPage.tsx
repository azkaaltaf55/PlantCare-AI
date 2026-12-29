import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  Camera,
  ImagePlus,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { predictLeafImage } from '../api';
import type { StoredResult } from '../types';

interface DetectPageProps {
  onNewResult: (entry: StoredResult) => void;
}

const MAX_MB = 10;

export function DetectPage({ onNewResult }: DetectPageProps) {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);

  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const acceptFile = (selected: File | undefined) => {
    if (!selected) return;
    setError(null);

    if (selected.type && !selected.type.startsWith('image/')) {
      setError('Please select a valid image file (JPG, PNG, or WebP).');
      return;
    }
    if (selected.size > MAX_MB * 1024 * 1024) {
      setError(`This file is larger than ${MAX_MB} MB. Please choose a smaller photo.`);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setPreviewUrl(URL.createObjectURL(selected));
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    acceptFile(e.target.files?.[0]);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    acceptFile(e.dataTransfer.files?.[0]);
  };

  const handleClear = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
    if (cameraInputRef.current) cameraInputRef.current.value = '';
  };

  const handleSubmit = async () => {
    if (!file) {
      setError('Please upload or capture a plant leaf photo first.');
      return;
    }
    setLoading(true);
    setError(null);

    try {
      const response = await predictLeafImage(file, 5);
      const entry: StoredResult = {
        id: `img-${Date.now()}`,
        createdAt: new Date().toISOString(),
        kind: 'image',
        previewUrl: previewUrl ?? undefined,
        fileName: file.name,
        data: response,
      };
      onNewResult(entry);
      navigate('/results');
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Could not reach the ML backend. Make sure FastAPI is running.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="stack">
      <div className="section-header">
        <span className="badge badge-ml" style={{ marginBottom: 8 }}>
          Real ML • MobileNetV2 (38 PlantVillage Classes)
        </span>
        <h1>Image Disease Detection</h1>
        <p className="subtitle">
          Upload a clear photo of a single plant leaf. The backend runs preprocessing and genuine
          neural network inference to compute top-5 softmax probabilities.
        </p>
      </div>

      <section className="card stack">
        {/* Hidden inputs: one for gallery/file picker, one direct camera capture on Android */}
        <input
          ref={fileInputRef}
          id="leaf-file-input"
          type="file"
          accept="image/jpeg,image/png,image/webp,image/*"
          onChange={handleFileChange}
          hidden
        />
        <input
          ref={cameraInputRef}
          id="leaf-camera-input"
          type="file"
          accept="image/*"
          capture="environment"
          onChange={handleFileChange}
          hidden
        />

        {!previewUrl ? (
          <div
            className={`dropzone${dragging ? ' dragging' : ''}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
            }}
          >
            <ImagePlus size={38} color="#15803d" />
            <div>
              <strong>Tap to upload a leaf photo</strong>
              <p className="subtitle" style={{ fontSize: '0.88rem', marginTop: 4 }}>
                or drag &amp; drop here • JPG, PNG, WebP (max {MAX_MB} MB)
              </p>
            </div>
          </div>
        ) : (
          <div className="stack-sm">
            <div className="preview-box">
              <img src={previewUrl} alt="Selected plant leaf preview" />
            </div>
            <div className="meta-row">
              <span className="subtitle" style={{ fontSize: '0.85rem' }}>
                {file?.name} ({((file?.size ?? 0) / 1024).toFixed(0)} KB)
              </span>
              <button type="button" className="btn btn-ghost" onClick={handleClear}>
                <Trash2 size={16} /> Remove
              </button>
            </div>
          </div>
        )}

        <div className="grid-2">
          <button
            id="btn-take-photo"
            type="button"
            className="btn btn-secondary btn-block"
            onClick={() => cameraInputRef.current?.click()}
            disabled={loading}
          >
            <Camera size={18} />
            Use Phone Camera
          </button>
          <button
            id="btn-choose-file"
            type="button"
            className="btn btn-secondary btn-block"
            onClick={() => fileInputRef.current?.click()}
            disabled={loading}
          >
            <Upload size={18} />
            Choose from Gallery
          </button>
        </div>

        {error && (
          <div className="alert alert-error" role="alert">
            <AlertCircle size={18} />
            <div>
              <strong>Detection failed:</strong> {error}
            </div>
          </div>
        )}

        <button
          id="btn-analyze-image"
          type="button"
          className="btn btn-primary btn-block"
          onClick={handleSubmit}
          disabled={!file || loading}
        >
          {loading ? (
            <>
              <span className="spinner" />
              Running MobileNetV2 inference...
            </>
          ) : (
            <>
              <Sparkles size={18} />
              Analyze Leaf with ML
            </>
          )}
        </button>
      </section>

      <section className="card card-tight stack-sm">
        <h3>Photo Tips for Best Accuracy</h3>
        <ul className="clean-list">
          <li>Center a <strong>single affected leaf</strong> against a plain background.</li>
          <li>Take the photo in bright natural daylight without harsh shadows or flash glare.</li>
          <li>Avoid blurry close-ups; keep the camera steady about 15–25 cm from the leaf.</li>
          <li>
            Remember: the model only knows the <strong>38 PlantVillage classes</strong> (14 crops).
            If you don&apos;t have a clear photo, try{' '}
            <button
              type="button"
              className="btn-ghost"
              style={{ padding: 0, minHeight: 'auto', color: '#15803d', textDecoration: 'underline' }}
              onClick={() => navigate('/symptoms')}
            >
              Symptom Analysis (NLP)
            </button>
            .
          </li>
        </ul>
      </section>
    </div>
  );
}
