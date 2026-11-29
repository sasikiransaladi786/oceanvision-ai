
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "OceanVision AI | Underwater Instance Segmentation",
  description:
    "GPU-accelerated fish detection and instance segmentation using YOLO, FastAPI and Next.js.",
  keywords: [
    "OceanVision AI",
    "Computer Vision",
    "YOLO",
    "Instance Segmentation",
    "Marine Monitoring",
    "Deep Learning",
    "PyTorch"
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
