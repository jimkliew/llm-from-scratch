import { defineConfig } from 'vite';

export default defineConfig({
  // Deployed at the domain root on Vercel.
  base: './',

  build: {
    outDir: 'dist',
    // The course is one page of many chapters; each chapter is a dynamic import
    // so a visitor only downloads the chapters they actually open.
    target: 'es2022',
    sourcemap: true,
    rollupOptions: {
      output: {
        // Keep chapter chunks recognisable in the network panel — this site is
        // meant to be inspected by the people learning from it.
        chunkFileNames: 'assets/[name]-[hash].js',
      },
    },
  },

  server: {
    port: 5173,
    open: false,
  },
});
