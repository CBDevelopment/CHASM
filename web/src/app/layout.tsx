import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";
import "./classic.css";

export const metadata: Metadata = {
  title: "Synoptic Map Viewer",
  description: "CHASM coronal hole annotation",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
