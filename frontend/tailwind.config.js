/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "monospace"],
        pixel: ['"Press Start 2P"', "monospace"],
        retro: ["VT323", "monospace"],
      },
      colors: {
        gba: {
          navy: "#181828",
          umber: "#241814",
          cream: "#F8F8F8",
          shadow: "#D0D0D8",
          amber: "#F0A830",
          teal: "#309898",
        },
      },
    },
  },
  plugins: [],
};
