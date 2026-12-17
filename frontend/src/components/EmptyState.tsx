import { AlertTriangle, RefreshCw } from "lucide-react";

interface Props {
  title: string;
  description: string;
  onRetry?: () => void;
  tone?: "neutral" | "error";
}

export function EmptyState({ title, description, onRetry, tone = "neutral" }: Props) {
  const accent =
    tone === "error"
      ? "border-[#a64d55]/35 bg-[#12080a]/80"
      : "border-white/[0.08] bg-[#07090d]/75";
  return (
    <div
      className={`flex flex-col items-center justify-center rounded-2xl border p-8 text-center backdrop-blur-md ${accent}`}
    >
      <AlertTriangle
        className={`h-7 w-7 ${tone === "error" ? "text-[#d4848c]" : "text-[#8ba6c4]/80"}`}
      />
      <h3 className="mt-3 text-sm font-semibold tracking-wide text-[#e6e9ef]">{title}</h3>
      <p className="mt-1.5 max-w-md text-xs leading-relaxed text-[#8b93a2]">{description}</p>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="mt-4 inline-flex items-center gap-2 rounded-lg border border-[#8ba6c4]/30 bg-[#8ba6c4]/10 px-4 py-1.5 text-xs font-medium text-[#d4d8e0] transition hover:bg-[#8ba6c4]/20"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry Connection
        </button>
      )}
    </div>
  );
}
