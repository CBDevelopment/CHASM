/** @type {import('next').NextConfig} */
export default {
  output: "export", // static HTML/JS/CSS in out/, no Node needed at runtime
  images: { unoptimized: true },
  trailingSlash: false,
  reactStrictMode: true,
};
