interface Props {
  label: string;
  tone?: "ok" | "warn" | "danger" | "info" | "neutral";
}

const TONE_MAP: Record<NonNullable<Props["tone"]>, string> = {
  ok: "border-[#6b8cae]/35 bg-[#6b8cae]/10 text-[#b8cce0]",
  warn: "border-[#b8864b]/35 bg-[#b8864b]/10 text-[#d8b482]",
  danger: "border-[#a64d55]/40 bg-[#a64d55]/15 text-[#df9ca2]",
  info: "border-[#8ba6c4]/30 bg-[#8ba6c4]/10 text-[#c4d2e3]",
  neutral: "border-white/10 bg-white/[0.04] text-[#9aa2b1]",
};

export function StatusBadge({ label, tone = "neutral" }: Props) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tracking-wide ${TONE_MAP[tone]}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current opacity-85" />
      {label}
    </span>
  );
}
