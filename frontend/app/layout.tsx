import "./globals.css";

export const metadata = {
  title: "ML Platform — Feature Store & Drift Monitor",
  description: "Feature store ingestion and model drift monitoring dashboard",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
