export const metadata = {
  title: "Atlas Alpha — Financial Intelligence",
  description: "Multi-Source Financial Intelligence RAG for Quant Research",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, background: "#0a0a0a", color: "#eee" }}>
        {children}
      </body>
    </html>
  );
}