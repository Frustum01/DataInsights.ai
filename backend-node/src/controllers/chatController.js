import path from "path";
import { spawn } from "child_process";
import axios from "axios";
import { pool } from "../config/db.js";
import { validateDatasetAccess, getDatasetPaths } from "../utils/accessUtils.js";
import fs from "fs/promises";
import { logActivity, logChatActivity, logPermissionActivity } from "./activityController.js";


export const askQuestion = async (req, res) => {
  const { message, question, datasetId } = req.body;
  const queryText = (message || question || "").trim();
  const userEmail = req.user?.email;

  if (!queryText || !datasetId) {
    return res.status(400).json({ success: false, message: "Message and datasetId are required." });
  }

  try {
    const userRes = await pool.query("SELECT user_id, role, company_id FROM users WHERE email = $1", [userEmail]);
    const user = userRes.rows[0];
    if (!user) return res.status(401).json({ success: false, message: "User not found" });

    // 1. Permission Check
    // Get granular permissions from database
    let granularPerms = { can_view: false, can_edit: false, can_query: false };
    
    if (user.role === 'admin') {
      granularPerms = { can_view: true, can_edit: true, can_query: true };
    } else {
      const permRes = await pool.query(
        "SELECT can_view, can_edit, can_query FROM permissions WHERE user_id = $1 AND dataset_id = $2",
        [user.user_id, datasetId]
      );
      if (permRes.rows.length > 0) {
        granularPerms = permRes.rows[0];
      }
    }

    if (!granularPerms.can_view && !granularPerms.can_query) {
      return res.status(403).json({ success: false, message: "Forbidden: You do not have access to this dataset" });
    }

    const dsRes = await pool.query("SELECT file_name FROM datasets WHERE dataset_id = $1", [datasetId]);
    if (!dsRes.rows[0]) return res.status(404).json({ success: false, message: "Dataset not found" });

    const { file_name } = dsRes.rows[0];
    const paths = getDatasetPaths(datasetId, file_name);

    // 2. Resolve the best available CSV file (cleaned > working > raw)
    let csvFilePath = null;
    for (const candidate of [paths.cleaned, paths.working, paths.raw]) {
      try { await fs.access(candidate); csvFilePath = candidate; break; } catch {}
    }

    if (!csvFilePath) {
      return res.json({
        success: true,
        source: "fallback",
        answer: "⚠️ This dataset has not been finalized yet. Please complete the cleaning process first."
      });
    }

    const sessionId = `${user.user_id}_${datasetId}`;

    // Ensure dataset is loaded in the Python API
    try {
      await axios.post('http://localhost:8100/datasets/load', {
        dataset_id: file_name
      });
    } catch (err) {
      console.error("Failed to load dataset in python API:", err.message);
      return res.status(500).json({ success: false, message: "Query engine unavailable" });
    }

    // Set up SSE headers
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();

    // Call the streaming Python API
    try {
      const pyRes = await axios({
        method: 'post',
        url: 'http://localhost:8100/chat',
        data: {
          session_id: sessionId,
          dataset_id: file_name,
          question: queryText
        },
        responseType: 'stream'
      });

      // Pipe the stream to the client
      pyRes.data.pipe(res);
      
      // We could capture the stream to log activity, but streaming means it's asynchronous to the response
      // We will skip deep query logging for the proxy or log it when the stream ends if needed.
    } catch (streamErr) {
      console.error("Streaming error:", streamErr.message);
      res.end(`data: {"type": "error", "content": "Streaming connection failed."}\n\n`);
    }

  } catch (err) {
    console.error("askQuestion error:", err);
    return res.status(500).json({ success: false, message: "Internal server error" });
  }
};

export const startChatSession = async (req, res) => {
  try {
    const { datasetId } = req.body;
    const userId = req.user.user_id;
    const email = req.user.email;
    
    const dsRes = await pool.query("SELECT dataset_name FROM datasets WHERE dataset_id = $1", [datasetId]);
    const dsName = dsRes.rows[0]?.dataset_name || "Unknown Dataset";
    
    await logChatActivity(userId, null, email, datasetId, dsName, "CHAT_START");
    res.json({ success: true });
  } catch (err) {
    res.status(500).json({ success: false });
  }
};

export const endChatSession = async (req, res) => {
  try {
    const { datasetId, reason } = req.body; // reason: 'closed', 'cleared'
    const userId = req.user.user_id;
    const email = req.user.email;
    
    const dsRes = await pool.query("SELECT dataset_name FROM datasets WHERE dataset_id = $1", [datasetId]);
    const dsName = dsRes.rows[0]?.dataset_name || "Unknown Dataset";
    
    await logChatActivity(userId, null, email, datasetId, dsName, "CHAT_END", `Session ended: ${reason || 'User finished'}`);
    res.json({ success: true });
  } catch (err) {
    res.status(500).json({ success: false });
  }
};
