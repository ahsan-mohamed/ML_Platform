"use client";

import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine, ResponsiveContainer, Cell } from "recharts";

type FeatureDrift = { feature: string; psi: number; psi_severity: string };

function colorFor(psi: number) {
  if (psi >= 0.25) return "#f87171";
  if (psi >= 0.1) return "#fbbf24";
  return "#34d399";
}

export default function FeatureDriftBar({ data }: { data: FeatureDrift[] }) {
  const top = [...data].sort((a, b) => b.psi - a.psi).slice(0, 12);

  return (
    <ResponsiveContainer width="100%" height={340}>
      <BarChart data={top} layout="vertical" margin={{ top: 5, right: 30, left: 100, bottom: 5 }}>
        <CartesianGrid stroke="#233149" strokeDasharray="3 3" horizontal={false} />
        <XAxis type="number" stroke="#7f8ea3" />
        <YAxis type="category" dataKey="feature" stroke="#7f8ea3" width={120} tick={{ fontSize: 11 }} />
        <Tooltip contentStyle={{ background: "#131c2e", border: "1px solid #233149", borderRadius: 8 }} />
        <ReferenceLine x={0.1} stroke="#fbbf24" strokeDasharray="4 4" />
        <ReferenceLine x={0.25} stroke="#f87171" strokeDasharray="4 4" />
        <Bar dataKey="psi" radius={[0, 4, 4, 0]}>
          {top.map((entry, i) => (
            <Cell key={i} fill={colorFor(entry.psi)} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
