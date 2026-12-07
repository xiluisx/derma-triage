import type { Metadata } from "next";

const TITLE = "Auditoría de sesgo por tono de piel";
const DESCRIPTION =
  "Evaluación de ConvNeXt-T sobre 16,352 imágenes de Fitzpatrick17k (5-fold CV) con intervalos de confianza por tono de piel, comparación contra VLMs y puerta de cuantización.";

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  alternates: { canonical: "/auditoria" },
  openGraph: {
    type: "website",
    locale: "es_MX",
    url: "/auditoria",
    siteName: "derma-triage",
    title: `${TITLE} · derma-triage`,
    description: DESCRIPTION,
    images: [
      {
        url: "/og-image.png",
        width: 1200,
        height: 630,
        type: "image/png",
        alt: "derma-triage: auditoría de recall de cáncer por tono de piel Fitzpatrick",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: `${TITLE} · derma-triage`,
    description: DESCRIPTION,
    images: ["/og-image.png"],
  },
};

export default function AuditoriaLayout({ children }: { children: React.ReactNode }) {
  return children;
}
