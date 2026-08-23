"use client";

import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine, ResponsiveContainer } from "recharts";

type DriftPoint = {
  batch_index: number;
  overall_status: "healthy" | "warning" | "critical";
  prediction_drift: { psi: number };
};

const STATUS_COLOR: Record<string, string> = {
  healthy: "#34d399",
  warning: "#fbbf24",
  critical: "#f87171",
};

export default function DriftTrendChart({ data }: { data: DriftPoint[] }) {
  const chartData = data
    .filter((d) => d?.prediction_drift != null)
    .map((d) => ({
      batch: d.batch_index,
      psi: d.prediction_drift.psi,
      status: d.overall_status,
    }));

  return (
    <ResponsiveContainer width="100%" height={280}>
      <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
        <CartesianGrid stroke="#233149" strokeDasharray="3 3" />
        <XAxis dataKey="batch" stroke="#7f8ea3" label={{ value: "Ingestion batch", position: "insideBottom", offset: -2, fill: "#7f8ea3" }} />
        <YAxis stroke="#7f8ea3" label={{ value: "Prediction PSI", angle: -90, position: "insideLeft", fill: "#7f8ea3" }} />
        <Tooltip
          contentStyle={{ background: "#131c2e", border: "1px solid #233149", borderRadius: 8 }}
          labelStyle={{ color: "#e2e8f0" }}
        />
        <ReferenceLine y={0.1} stroke="#fbbf24" strokeDasharray="4 4" />
        <ReferenceLine y={0.25} stroke="#f87171" strokeDasharray="4 4" />
        <Line
          type="monotone"
          dataKey="psi"
          stroke="#60a5fa"
          strokeWidth={2.5}
          dot={(props: any) => {
            const { cx, cy, payload } = props;
            return <circle key={payload.batch} cx={cx} cy={cy} r={5} fill={STATUS_COLOR[payload.status]} stroke="#0b1120" strokeWidth={1.5} />;
          }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
