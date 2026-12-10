// Types mirror docs/gui-api-contract.md. All coordinates are display pixels.

export type Point = [number, number];
export type Polygon = Point[];
export type Confidence = "1" | "2" | "3" | "4";
export type Polarity = "+" | "-";
export type Quality = "Good" | "Bad";

export interface MaskPayload {
  id: string;
  area: number;
  predicted_iou: number | null;
  derived: boolean;
  bbox: [number, number, number, number];
  polygons: Polygon[];
}

export interface SavedAnnotation {
  mask: MaskPayload;
  confidence: Confidence;
  id: string;
  polarity: Polarity;
  flagged: boolean;
}

export interface SavedSelection {
  annotations: SavedAnnotation[];
  true_chs: number;
  quality: Quality;
  elapsed_seconds: number;
}

export interface DrawingPayload {
  index: number;
  name: string;
  year: string;
  date: string;
  time: string | null;
  width: number;
  height: number;
  display_width: number;
  display_height: number;
  scale: number;
  image_url: string;
  masks: MaskPayload[];
  existing: SavedSelection | null;
  warnings: string[];
}

export interface SessionInfo {
  total: number;
  done: number;
  config: { min_area: number; max_area: number };
  current: number | null;
}

export interface SaveRequest {
  annotations: {
    mask_id: string;
    confidence: Confidence;
    id: string;
    polarity: Polarity;
    flagged: boolean;
  }[];
  true_chs: number;
  no_ch: boolean;
  quality: Quality;
  elapsed_seconds: number;
}

export interface SaveResponse {
  saved: true;
  npz: string;
  json: string;
  warnings: string[];
}

export type NextResponse = { drawing: DrawingPayload } | { finished: true };
