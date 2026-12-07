import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

const SITE_URL = "https://derma.luisv.dev";
const DEFAULT_TITLE = "Triaje de piel · Auditoría de sesgo por tono";
const DEFAULT_DESCRIPTION =
  "Clasificador de lesiones de piel ConvNeXt-T en tu navegador (ONNX Runtime Web + Grad-CAM), con auditoría de equidad por tono Fitzpatrick. Tus fotos nunca salen del dispositivo.";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: DEFAULT_TITLE,
    template: "%s · derma-triage",
  },
  description: DEFAULT_DESCRIPTION,
  applicationName: "derma-triage",
  authors: [{ name: "Luis Velasco", url: "https://luisv.dev" }, { name: "Jaime Contreras" }],
  openGraph: {
    type: "website",
    locale: "es_MX",
    url: SITE_URL,
    siteName: "derma-triage",
    title: DEFAULT_TITLE,
    description: DEFAULT_DESCRIPTION,
    images: [
      {
        url: "/og-image.png",
        width: 1200,
        height: 630,
        type: "image/png",
        alt: "derma-triage: clasificador ConvNeXt-T en el navegador con auditoría de recall por tono de piel Fitzpatrick",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: DEFAULT_TITLE,
    description: DEFAULT_DESCRIPTION,
    images: ["/og-image.png"],
  },
  robots: {
    index: true,
    follow: true,
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="es">
      <head>
        <link rel="icon" href="/favicon.svg" type="image/svg+xml" />
      </head>
      <body className="min-h-dvh bg-white text-neutral-900 dark:bg-neutral-950 dark:text-neutral-100">
        <header className="border-b">
          <nav className="mx-auto max-w-4xl flex gap-6 px-4 py-3 text-sm">
            <Link href="/" className="font-semibold">Analizar</Link>
            <Link href="/auditoria">Auditoría</Link>
          </nav>
        </header>
        <main className="mx-auto max-w-4xl px-4 py-8">{children}</main>
        <footer className="mx-auto max-w-4xl px-4 pb-8 text-xs text-neutral-500">
          Proyecto académico. <strong>No es una herramienta de diagnóstico</strong> y no sustituye la consulta con un
          dermatólogo. Las fotos se procesan en tu dispositivo y nunca se envían a un servidor.
        </footer>
      </body>
    </html>
  );
}
