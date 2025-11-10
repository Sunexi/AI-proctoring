import React from "react";

export default function Proctoring() {
  return (
    <div style={{ textAlign: "center" }}>
      <h1>AI Proctoring (YOLOv8 Nano)</h1>
      <img
        src="http://localhost:5000/video_feed"
        alt="Live Proctor Feed"
        style={{
          width: "720px",
          border: "3px solid #333",
          borderRadius: "10px",
          marginTop: "20px",
        }}
      />
      <p>🔍 Monitoring for multiple faces...</p>
    </div>
  );
}
