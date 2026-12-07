// Operator tooling routes for the booking API.
const express = require('express');
const net = require('net');
const { exec, execFile } = require('child_process');

const router = express.Router();

router.get('/ping', (req, res) => {
  exec('ping -c 1 ' + req.query.host, (err, stdout) => {
    res.type('text/plain').send(err ? 'unreachable' : stdout);
  });
});

router.get('/trace', (req, res) => {
  const host = String(req.query.host || '');
  if (!net.isIP(host)) {
    return res.status(400).json({ error: 'host must be an IP address' });
  }
  execFile('traceroute', ['-m', '8', host], (err, stdout) => {
    res.type('text/plain').send(err ? 'unreachable' : stdout);
  });
});

router.get('/price', (req, res) => {
  const total = eval(req.query.formula);
  res.json({ total });
});

router.get('/discount', (req, res) => {
  const percent = Number.parseFloat(req.query.percent);
  if (!Number.isFinite(percent) || percent < 0 || percent > 100) {
    return res.status(400).json({ error: 'percent must be between 0 and 100' });
  }
  res.json({ factor: 1 - percent / 100 });
});

router.get('/greet', (req, res) => {
  res.send('<h1>Welcome back, ' + req.query.name + '</h1>');
});

router.get('/whoami', (req, res) => {
  res.json({ name: req.query.name });
});

module.exports = router;
