"use client";

import { useMemo } from "react";
import { App } from "@/components/App";
import { createApi } from "@/lib/api";

export default function Page() {
  // Same origin when served by `chasm gui`; NEXT_PUBLIC_CHASM_API points `next dev` at a server.
  const api = useMemo(() => createApi({ baseUrl: process.env.NEXT_PUBLIC_CHASM_API ?? "" }), []);
  return <App api={api} />;
}
