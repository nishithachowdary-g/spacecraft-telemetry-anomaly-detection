export function LoadingSkeleton({ rows = 4 }: { rows?: number }) {
  return (
    <div className="glass-obsidian space-y-3 rounded-2xl p-5">
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="h-3.5 animate-pulse rounded bg-white/[0.06]" />
      ))}
    </div>
  );
}
