export interface DiseaseRecord {
  id: string;
  label: string;
  display_name: string;
  crop: string;
  is_healthy: boolean;
  category: 'Fungal' | 'Bacterial' | 'Viral' | 'Pest' | 'Healthy' | string;
  pathogen: string;
  severity: 'None' | 'Low' | 'Moderate' | 'High' | 'Critical' | string;
  summary: string;
  symptoms: string[];
  symptom_keywords: string[];
  causes: string;
  organic_treatment: string[];
  conventional_treatment: string[];
  prevention: string[];
  recovery_note: string;
}

export interface PredictionItem {
  rank: number;
  label: string;
  disease_id: string | null;
  display_name: string;
  crop: string | null;
  category: string | null;
  confidence: number;
  confidence_percent: number;
}

export interface ImagePredictionResponse {
  analysis_type: 'ml_image_classification';
  disclaimer: string;
  model_info: {
    model_name: string;
    model_source: string;
    architecture: string;
    device: string;
    num_classes: number;
  };
  inference_time_ms: number;
  image_dimensions: {
    width: number;
    height: number;
  };
  top_prediction: PredictionItem;
  top_k_predictions: PredictionItem[];
  confidence_level: 'high' | 'moderate' | 'low';
  uncertainty_warning: string | null;
  disease_details: DiseaseRecord | null;
}

export interface SymptomMatchItem {
  rank: number;
  similarity_score: number;
  similarity_percent: number;
  matched_terms: string[];
  explanation: string;
  crop_match: boolean;
  disease: DiseaseRecord;
}

export interface GeminiDiseaseSuggestion {
  name: string;
  likelihood: 'High' | 'Moderate' | 'Low' | string;
  reasoning: string;
  in_plantvillage_library: boolean;
}

export interface GeminiSymptomAnalysis {
  symptom_summary: string;
  possible_diseases: GeminiDiseaseSuggestion[];
  plant_care_guidance: string[];
  questions_to_narrow_down: string[];
  when_to_seek_expert: string;
}

export interface SymptomAnalysisResponse {
  analysis_type: 'nlp_symptom_match';
  notice: string;
  method: string;
  external_ai_used: boolean;
  external_ai_provider: string | null;
  external_ai_summary: string | null;
  external_ai_error: string | null;
  gemini_analysis: GeminiSymptomAnalysis | null;
  query: string;
  detected_crop: string | null;
  extracted_keywords: string[];
  matches: SymptomMatchItem[];
  no_strong_match_warning: string | null;
}

export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  ml_model: {
    loaded: boolean;
    model_name: string;
    model_source: string;
    architecture: string;
    device: string;
    num_classes: number;
    low_confidence_threshold: number;
    load_error: string | null;
  };
  nlp_engine: {
    method: string;
    corpus_documents: number;
    gemini_configured?: boolean;
    gemini_model?: string | null;
    external_ai_configured: boolean;
    external_ai_model: string | null;
  };
  database: {
    total_classes: number;
    disease_classes: number;
    healthy_classes: number;
    total_crops: number;
    crops: string[];
    categories: string[];
  };
}

export type StoredResult =
  | {
      id: string;
      createdAt: string;
      kind: 'image';
      previewUrl?: string;
      fileName?: string;
      data: ImagePredictionResponse;
    }
  | {
      id: string;
      createdAt: string;
      kind: 'symptom';
      data: SymptomAnalysisResponse;
    };
