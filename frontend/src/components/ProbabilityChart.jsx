import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useTheme } from '../context/ThemeContext';

export function ProbabilityChart({ probabilities, predictedClass }) {
  const { isDark } = useTheme();
  const data = Object.entries(probabilities || {})
    .map(([name, value]) => ({
      name,
      percent: Number((value * 100).toFixed(1)),
      isTop: name === predictedClass,
    }))
    .sort((a, b) => b.percent - a.percent);

  const gridColor = isDark ? '#26354d' : '#d8e3dd';
  const tickColor = isDark ? '#9fb2cc' : '#475569';
  const labelColor = isDark ? '#e6edf7' : '#0f172a';
  const tooltipStyle = isDark
    ? { background: '#111b2e', border: '1px solid #334a6b', color: '#e6edf7', borderRadius: 6 }
    : { background: '#ffffff', border: '1px solid #cbd5e1', color: '#0f172a', borderRadius: 6 };

  return (
    <div style={{ width: '100%', height: 220 }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 20, left: 12, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={gridColor} horizontal={false} />
          <XAxis type="number" domain={[0, 100]} tickFormatter={(v) => `${v}%`} fontSize={12} stroke={tickColor} />
          <YAxis type="category" dataKey="name" width={88} fontSize={12} stroke={labelColor} />
          <Tooltip formatter={(v) => [`${v}%`, 'Probability']} contentStyle={tooltipStyle} />
          <Bar dataKey="percent" radius={[0, 4, 4, 0]}>
            {data.map((entry) => (
              <Cell
                key={entry.name}
                fill={
                  entry.isTop
                    ? entry.name === 'notumor'
                      ? isDark ? '#34d399' : '#065f46'
                      : isDark ? '#f87171' : '#b91c1c'
                    : isDark ? '#60a5fa' : '#93c5fd'
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
