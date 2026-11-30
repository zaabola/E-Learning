import React, { useEffect, useRef, useState } from "react";
import { ExternalLink, FileText, Film, Image as ImageIcon, Music, X } from "lucide-react";
import { api } from "../api/client";
import type { CitationSummary } from "../types/educast";

interface SourceDrawerProps {
  citation: CitationSummary | null;
  onClose: () => void;
}

export const SourceDrawer: React.FC<SourceDrawerProps> = ({ citation, onClose }) => {
  const [previewUnits, setPreviewUnits] = useState<
    Array<{ unit_id: string; text: string; provenance: Record<string, unknown> }>
  >([]);
  const [loading, setLoading] = useState(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    if (!citation) return;
    setLoading(true);
    api
      .getSourceTextPreview(citation.source_id, {
        page: citation.page ?? undefined,
        slide: citation.slide ?? undefined,
      })
      .then((res) => setPreviewUnits(res.units))
      .catch(() => setPreviewUnits([]))
      .finally(() => setLoading(false));
  }, [citation]);

  useEffect(() => {
    if (!citation || citation.timestamp == null) return;
    const seekTime = Math.max(0, citation.timestamp);
    const v = videoRef.current;
    if (v) {
      const onLoaded = () => {
        v.currentTime = seekTime;
      };
      v.addEventListener("loadedmetadata", onLoaded, { once: true });
      if (v.readyState >= 1) v.currentTime = seekTime;
    }
    const a = audioRef.current;
    if (a) {
      const onLoaded = () => {
        a.currentTime = seekTime;
      };
      a.addEventListener("loadedmetadata", onLoaded, { once: true });
      if (a.readyState >= 1) a.currentTime = seekTime;
    }
  }, [citation]);

  if (!citation) return null;

  const fileUrl = `/api/courses/sources/${citation.source_id}/file`;
  const pdfPageUrl = `/api/courses/sources/${citation.source_id}/pdf-page?page=${citation.page ?? 1}&dpi=160`;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/65 backdrop-blur-sm">
      <div className="flex h-full w-full max-w-xl flex-col border-l border-slate-700 bg-slate-900 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between border-b border-slate-800 p-4">
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded bg-amber-400/20 px-2 py-0.5 font-mono text-[11px] uppercase text-amber-300">
                {citation.modality}
              </span>
              {citation.page != null && (
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                  Page {citation.page}
                </span>
              )}
              {citation.slide != null && (
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                  Slide {citation.slide}
                </span>
              )}
              {citation.timestamp != null && (
                <span className="rounded bg-teal-500/20 px-2 py-0.5 font-mono text-[11px] text-teal-300">
                  {citation.timestamp.toFixed(1)}s
                  {citation.timestamp_end != null ? ` – ${citation.timestamp_end.toFixed(1)}s` : ""}
                </span>
              )}
            </div>
            <h3 className="mt-1.5 text-sm font-bold text-white">{citation.source_file}</h3>
            <p className="font-mono text-[10px] text-slate-400">
              source_id: {citation.source_id}
              {citation.bounding_box ? ` • bbox: [${citation.bounding_box.join(", ")}]` : ""}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <a
              href={fileUrl}
              target="_blank"
              rel="noreferrer"
              className="rounded-lg border border-slate-700 p-1.5 text-slate-300 hover:bg-slate-800"
              title="Open raw file"
            >
              <ExternalLink className="h-4 w-4" />
            </a>
            <button
              onClick={onClose}
              className="rounded-lg border border-slate-700 p-1.5 text-slate-300 hover:bg-slate-800"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {/* PDF Exact Page Render */}
          {citation.modality === "pdf" && (
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                <FileText className="h-4 w-4 text-amber-300" />
                Rendered PDF Page {citation.page ?? 1}
              </div>
              <div className="overflow-hidden rounded-xl border border-slate-700 bg-white">
                <img
                  src={pdfPageUrl}
                  alt={`PDF page ${citation.page ?? 1}`}
                  className="w-full object-contain"
                />
              </div>
            </div>
          )}

          {/* Image or Video Keyframe */}
          {(citation.modality === "image" || citation.modality === "video_keyframe") && (
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                <ImageIcon className="h-4 w-4 text-amber-300" />
                {citation.modality === "video_keyframe"
                  ? "Extracted Scene-Change Keyframe"
                  : "Original Source Image"}
              </div>
              <div className="overflow-hidden rounded-xl border border-slate-700 bg-slate-950 p-2">
                <img
                  src={citation.keyframe_url || fileUrl}
                  alt={citation.source_file}
                  className="max-h-80 w-full object-contain"
                />
              </div>
            </div>
          )}

          {/* Video Timestamp Player */}
          {citation.modality === "video" && (
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                <Film className="h-4 w-4 text-teal-300" />
                Source Video (seeked to {(citation.timestamp ?? 0).toFixed(1)}s)
              </div>
              <video
                ref={videoRef}
                src={fileUrl}
                controls
                className="w-full rounded-xl border border-slate-700 bg-black"
              />
            </div>
          )}

          {/* Audio Timestamp Player */}
          {citation.modality === "audio" && (
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                <Music className="h-4 w-4 text-teal-300" />
                Source Audio (seeked to {(citation.timestamp ?? 0).toFixed(1)}s)
              </div>
              <audio ref={audioRef} src={fileUrl} controls className="w-full" />
            </div>
          )}

          {/* Grounded Extracted Text Units */}
          <div className="space-y-2">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Stage 1 Extracted Grounding Excerpts
            </h4>
            {loading ? (
              <p className="text-xs text-slate-400">Loading source excerpts...</p>
            ) : previewUnits.length === 0 ? (
              <p className="text-xs text-slate-500">No text excerpts available.</p>
            ) : (
              previewUnits.map((u) => (
                <div
                  key={u.unit_id}
                  className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-xs leading-relaxed text-slate-200"
                >
                  <p className="whitespace-pre-wrap">{u.text}</p>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
