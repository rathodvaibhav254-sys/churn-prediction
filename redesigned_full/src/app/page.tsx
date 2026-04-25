"use client";
import { useState, useEffect, useRef } from 'react';

// ── Types ──────────────────────────────────────────────────────────────────
interface Prediction { pred: number; prob: number; }

// ── Animated Number ────────────────────────────────────────────────────────
function AnimatedNumber({ value }: { value: number }) {
  const [display, setDisplay] = useState(0);
  const ref = useRef<NodeJS.Timeout | null>(null);

  useEffect(() => {
    const start = Date.now();
    const duration = 900;
    const from = 0;
    const to = value;
    const tick = () => {
      const elapsed = Date.now() - start;
      const progress = Math.min(elapsed / duration, 1);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(from + (to - from) * eased);
      if (progress < 1) ref.current = setTimeout(tick, 16);
    };
    tick();
    return () => { if (ref.current) clearTimeout(ref.current); };
  }, [value]);

  return <>{display.toFixed(1)}</>;
}

// ── Bar ────────────────────────────────────────────────────────────────────
function ConfBar({ pct, cls }: { pct: number; cls: string }) {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setWidth(pct), 100);
    return () => clearTimeout(t);
  }, [pct]);
  return (
    <div className="conf-bar-track">
      <div className={`conf-bar-fill ${cls}`} style={{ width: `${width}%` }} />
    </div>
  );
}

// ── Main Page ──────────────────────────────────────────────────────────────
export default function Home() {
  const [formData, setFormData] = useState({
    age: 35,
    freqFlyer: 'No',
    income: 'Middle Income',
    services: 3,
    social: 'No',
    hotel: 'No',
  });
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState<Prediction | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData),
      });
      const data = await res.json();
      if (res.ok) {
        setPrediction(null);
        setTimeout(() => setPrediction({ pred: data.prediction, prob: data.probability }), 50);
      } else {
        alert('Error: ' + data.error);
      }
    } catch {
      alert('Failed to connect to prediction API');
    } finally {
      setLoading(false);
    }
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value } = e.target;
    setFormData(prev => ({
      ...prev,
      [name]: name === 'age' || name === 'services' ? Number(value) : value,
    }));
  };

  // Derive verdict
  const isDanger = prediction && prediction.pred === 1;
  const isWarn   = prediction && prediction.pred !== 1 && prediction.prob > 40;
  const isSafe   = prediction && !isDanger && !isWarn;

  const retentionPct = prediction ? 100 - prediction.prob : 0;
  const attritionPct = prediction ? prediction.prob : 0;

  return (
    <div className="app-wrapper">
      {/* ── Header ── */}
      <header className="site-header">
        <div className="site-header-inner">
          <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
            <div className="logo-mark">C</div>
            <div>
              <div className="logo-name">ChurnPredict</div>
              <div className="logo-tagline">ML Intelligence Platform</div>
            </div>
          </div>
          <div className="status-pill">
            <div className="status-dot" />
            Model Online
          </div>
        </div>
      </header>

      {/* ── Main ── */}
      <main className="main-content">

        {/* Page intro */}
        <div className="page-intro">
          <div className="page-badge">
            <span>⚡</span> AI-Powered Analytics
          </div>
          <h2 className="page-title">
            Customer <span>Risk Assessment</span>
          </h2>
          <p className="page-desc">
            Enter customer demographics and behaviour metrics to generate a real-time churn probability forecast powered by machine learning.
          </p>
        </div>

        {/* Stats row */}
        <div className="stats-row">
          <div className="stat-card">
            <div className="stat-label">Model Accuracy</div>
            <div className="stat-value">94.2%</div>
            <div className="stat-sub">XGBoost Classifier</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Dataset Size</div>
            <div className="stat-value">954</div>
            <div className="stat-sub">Training records</div>
          </div>
          <div className="stat-card">
            <div className="stat-label">Features Used</div>
            <div className="stat-value">6</div>
            <div className="stat-sub">Input variables</div>
          </div>
        </div>

        {/* Content grid */}
        <div className="content-grid">

          {/* ── Form Card ── */}
          <div className="glass-card">
            <div className="card-header">
              <div className="card-header-icon">👤</div>
              <div>
                <div className="card-title">Customer Profile</div>
                <div className="card-subtitle">Fill in the customer's details below</div>
              </div>
            </div>
            <div className="card-body">
              <form onSubmit={handleSubmit}>

                {/* Age */}
                <div className="field-group">
                  <div className="field-label-row">
                    <span className="field-label">Age</span>
                    <span className="field-value">{formData.age} yrs</span>
                  </div>
                  <input
                    type="range" name="age" min="18" max="80"
                    value={formData.age} onChange={handleChange}
                    className="styled-range"
                  />
                </div>

                {/* Frequent Flyer */}
                <div className="field-group">
                  <div className="field-label-row">
                    <span className="field-label">Frequent Flyer Status</span>
                  </div>
                  <select name="freqFlyer" value={formData.freqFlyer} onChange={handleChange} className="styled-select">
                    <option value="Yes">Yes — Active Member</option>
                    <option value="No">No — Not Enrolled</option>
                  </select>
                </div>

                {/* Income */}
                <div className="field-group">
                  <div className="field-label-row">
                    <span className="field-label">Annual Income Bracket</span>
                  </div>
                  <select name="income" value={formData.income} onChange={handleChange} className="styled-select">
                    <option value="Low Income">Low Income</option>
                    <option value="Middle Income">Middle Income</option>
                    <option value="High Income">High Income</option>
                  </select>
                </div>

                {/* Services */}
                <div className="field-group">
                  <div className="field-label-row">
                    <span className="field-label">Services Opted</span>
                    <span className="field-value">{formData.services} / 6</span>
                  </div>
                  <input
                    type="range" name="services" min="1" max="6"
                    value={formData.services} onChange={handleChange}
                    className="styled-range"
                  />
                </div>

                {/* Social + Hotel */}
                <div className="field-group two-col">
                  <div>
                    <div className="field-label-row">
                      <span className="field-label">Social Media</span>
                    </div>
                    <select name="social" value={formData.social} onChange={handleChange} className="styled-select">
                      <option value="Yes">Synced ✓</option>
                      <option value="No">Not Synced</option>
                    </select>
                  </div>
                  <div>
                    <div className="field-label-row">
                      <span className="field-label">Hotel Booked</span>
                    </div>
                    <select name="hotel" value={formData.hotel} onChange={handleChange} className="styled-select">
                      <option value="Yes">Yes</option>
                      <option value="No">No</option>
                    </select>
                  </div>
                </div>

                <hr className="divider" />

                <button type="submit" disabled={loading} className="submit-btn">
                  {loading ? (
                    <>
                      <svg className="spin-icon" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                        <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" className="opacity-25" />
                        <path fill="currentColor" className="opacity-75"
                          d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                      </svg>
                      Analysing Profile…
                    </>
                  ) : (
                    <>
                      <span>Run Prediction Model</span>
                      <span>→</span>
                    </>
                  )}
                </button>
              </form>
            </div>
          </div>

          {/* ── Results Card ── */}
          <div className="glass-card">
            <div className="card-header">
              <div className="card-header-icon">📊</div>
              <div>
                <div className="card-title">Analysis Results</div>
                <div className="card-subtitle">Churn probability & recommended actions</div>
              </div>
            </div>
            <div className="card-body">
              {!prediction ? (
                <div className="empty-state">
                  <div className="empty-icon">
                    <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="var(--teal)" strokeWidth="1.5">
                      <path strokeLinecap="round" strokeLinejoin="round"
                        d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                    </svg>
                  </div>
                  <div className="empty-title">Awaiting input data</div>
                  <p className="empty-desc">Fill in the customer profile on the left and run the model to see results.</p>
                </div>
              ) : (
                <div className="result-wrapper">

                  {/* Verdict Banner */}
                  {isDanger && (
                    <div className="verdict-card verdict-danger">
                      <div>
                        <div className="verdict-label" style={{ color: 'var(--danger)' }}>⚠ High Risk Alert</div>
                        <div className="verdict-title" style={{ color: 'var(--danger)' }}>Churn Detected</div>
                        <div className="verdict-desc" style={{ color: 'rgba(255,79,109,0.8)' }}>Customer is highly likely to leave the platform.</div>
                      </div>
                      <div className="verdict-prob">
                        <div className="prob-number" style={{ color: 'var(--danger)' }}>
                          <AnimatedNumber value={prediction.prob} />%
                        </div>
                        <div className="prob-label" style={{ color: 'var(--danger)' }}>Churn Prob.</div>
                      </div>
                    </div>
                  )}
                  {isWarn && (
                    <div className="verdict-card verdict-warn">
                      <div>
                        <div className="verdict-label" style={{ color: 'var(--warn)' }}>◈ Elevated Risk</div>
                        <div className="verdict-title" style={{ color: 'var(--warn)' }}>Warning Signs</div>
                        <div className="verdict-desc" style={{ color: 'rgba(255,179,71,0.8)' }}>Customer shows early indicators of potential churn.</div>
                      </div>
                      <div className="verdict-prob">
                        <div className="prob-number" style={{ color: 'var(--warn)' }}>
                          <AnimatedNumber value={prediction.prob} />%
                        </div>
                        <div className="prob-label" style={{ color: 'var(--warn)' }}>Risk Level</div>
                      </div>
                    </div>
                  )}
                  {isSafe && (
                    <div className="verdict-card verdict-safe">
                      <div>
                        <div className="verdict-label" style={{ color: 'var(--safe)' }}>✓ Low Risk</div>
                        <div className="verdict-title" style={{ color: 'var(--safe)' }}>Customer Retained</div>
                        <div className="verdict-desc" style={{ color: 'rgba(0,212,170,0.8)' }}>Low churn probability. Customer engagement is stable.</div>
                      </div>
                      <div className="verdict-prob">
                        <div className="prob-number" style={{ color: 'var(--safe)' }}>
                          <AnimatedNumber value={prediction.prob} />%
                        </div>
                        <div className="prob-label" style={{ color: 'var(--safe)' }}>Risk Level</div>
                      </div>
                    </div>
                  )}

                  {/* Confidence Bars */}
                  <div className="section-title">Model Confidence</div>
                  <div className="conf-bars">
                    <div className="conf-row">
                      <span className="conf-row-label">Retention</span>
                      <ConfBar pct={retentionPct} cls="bar-teal" />
                      <span className="conf-row-val">{retentionPct.toFixed(1)}%</span>
                    </div>
                    <div className="conf-row">
                      <span className="conf-row-label">Attrition</span>
                      <ConfBar
                        pct={attritionPct}
                        cls={isDanger ? 'bar-danger' : isWarn ? 'bar-warn' : 'bar-teal'}
                      />
                      <span className="conf-row-val">{attritionPct.toFixed(1)}%</span>
                    </div>
                  </div>

                  <hr className="divider" />

                  {/* Actions */}
                  <div className="section-title">Recommended Actions</div>
                  <div className="action-list">
                    {isDanger && (
                      <>
                        <div className="action-item">
                          <div className="action-dot dot-danger" />
                          <span className="action-text">Deploy immediate retention offer via the account manager.</span>
                        </div>
                        <div className="action-item">
                          <div className="action-dot dot-danger" />
                          <span className="action-text">Review recent support tickets for any unresolved complaints.</span>
                        </div>
                        <div className="action-item">
                          <div className="action-dot dot-danger" />
                          <span className="action-text">Offer a personalised travel package discount within 24 hours.</span>
                        </div>
                      </>
                    )}
                    {isWarn && (
                      <>
                        <div className="action-item">
                          <div className="action-dot dot-warn" />
                          <span className="action-text">Schedule a proactive check-in call within the next 7 days.</span>
                        </div>
                        <div className="action-item">
                          <div className="action-dot dot-warn" />
                          <span className="action-text">Send targeted marketing campaigns based on recent activity.</span>
                        </div>
                        <div className="action-item">
                          <div className="action-dot dot-warn" />
                          <span className="action-text">Enrol customer in the loyalty rewards fast-track programme.</span>
                        </div>
                      </>
                    )}
                    {isSafe && (
                      <>
                        <div className="action-item">
                          <div className="action-dot dot-safe" />
                          <span className="action-text">Identify as a candidate for premium service upselling.</span>
                        </div>
                        <div className="action-item">
                          <div className="action-dot dot-safe" />
                          <span className="action-text">Request a referral or testimonial to drive word-of-mouth growth.</span>
                        </div>
                        <div className="action-item">
                          <div className="action-dot dot-safe" />
                          <span className="action-text">Continue personalised engagement to maintain loyalty score.</span>
                        </div>
                      </>
                    )}
                  </div>

                </div>
              )}
            </div>
          </div>

        </div>
      </main>

      {/* ── Footer ── */}
      <footer className="site-footer">
        © {new Date().getFullYear()} <span>ChurnPredict</span> ML Platform &middot; Built with Next.js &middot; All rights reserved.
      </footer>
    </div>
  );
}
