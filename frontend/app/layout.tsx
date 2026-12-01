import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "OceanVision AI V3 | Marine Intelligence",
  description:
    "GPU-accelerated underwater instance segmentation, dual-model comparison and performance benchmarking using YOLO26 Nano and Medium.",
  keywords: [
    "OceanVision AI",
    "Computer Vision",
    "YOLO26",
    "Model Benchmarking",
    "Instance Segmentation",
    "Marine Monitoring",
    "PyTorch",
    "CUDA",
    "FastAPI",
    "Next.js"
  ]
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}