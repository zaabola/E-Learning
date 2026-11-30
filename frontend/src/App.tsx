import React, { useEffect, useState } from "react";
import { BarChart3, Cpu, Gamepad2, Home, Layers } from "lucide-react";
import { api } from "./api/client";
import { DashboardPage } from "./pages/DashboardPage";
import { LandingPage } from "./pages/LandingPage";
import { PlayerPage } from "./pages/PlayerPage";
import { WorkspacePage } from "./pages/WorkspacePage";
import type { HealthInfo } from "./types/educast";

type Tab = "landing" | "workspace" | "player" | "dashboard";

export const App: React.FC = () => {
  const [tab, setTab] = useState<Tab>("landing");
  const [activeEpisodeId, setActiveEpisodeId] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => {});
  }, []);

  const handleOpenEpisode = (epId: string) => {
    setActiveEpisodeId(epId);
    setTab("player");
  };

  const navItems: Array<{ id: Tab; label: string; icon: React.ElementType }> = [
    { id: "landing", label: "Overview", icon: Home },
    { id: "workspace", label: "Course Workspace", icon: Layers },
    { id: "player", label: "16-Bit Player", icon: Gamepad2 },
    { id: "dashboard", label: "Library & Eval", icon: BarChart3 },
  ];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <button
            onClick={() => setTab("landing")}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-amber-400/40 bg-gradient-to-br from-amber-400/20 to-teal-400/20 font-pixel text-xs text-amber-300">
              EC
            </div>
            <div>
              <div className="text-sm font-extrabold tracking-tight text-white">EduCast AI</div>
              <div className="font-mono text-[10px] text-slate-400">
                Multimodal Agentic 16-Bit Platform
              </div>
            </div>
          </button>

          <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-900 p-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                    active
                      ? "bg-amber-400 text-slate-950"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Live Backend Runtime Badge */}
          <div className="hidden items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/90 px-3 py-1.5 font-mono text-[10px] text-slate-300 lg:flex">
            <Cpu className="h-3.5 w-3.5 text-teal-300" />
            {health ? (
              <>
                <span className="uppercase text-emerald-300">{health.device}</span>
                <span className="text-slate-600">|</span>
                <span className={health.llm_configured ? "text-emerald-300" : "text-amber-300"}>
                  Qwen: {health.llm_configured ? "READY" : "SET .env KEY"}
                </span>
              </>
            ) : (
              <span className="text-slate-500">Backend Offline</span>
            )}
          </div>
        </div>
      </header>

      {/* Main View */}
      <main>
        {tab === "landing" && (
          <LandingPage
            onStartWorkspace={() => setTab("workspace")}
            onOpenDashboard={() => setTab("dashboard")}
          />
        )}
        {tab === "workspace" && <WorkspacePage onOpenEpisode={handleOpenEpisode} />}
        {tab === "player" && (
          <PlayerPage episodeId={activeEpisodeId} onSelectEpisode={setActiveEpisodeId} />
        )}
        {tab === "dashboard" && <DashboardPage onOpenEpisode={handleOpenEpisode} />}
      </main>
    </div>
  );
};

export default App;
