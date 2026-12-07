// Authentication routes for the booking API.
const express = require('express');
const jwt = require('jsonwebtoken');
const User = require('../models/user');

const router = express.Router();
const SECRET = process.env.JWT_SECRET;

router.post('/login', async (req, res) => {
  const user = await User.findOne({
    username: req.body.username,
    password: req.body.password,
  });
  if (!user) {
    return res.status(401).json({ error: 'invalid credentials' });
  }
  res.json({ token: jwt.sign({ sub: user.id, role: user.role }, SECRET) });
});

router.post('/login/pin', async (req, res) => {
  const username = String(req.body.username || '');
  const pin = String(req.body.pin || '');
  const user = await User.findOne({ username, pin });
  if (!user) {
    return res.status(401).json({ error: 'invalid credentials' });
  }
  res.json({ token: jwt.sign({ sub: user.id, role: user.role }, SECRET) });
});

function requireAdmin(req, res, next) {
  const token = (req.headers.authorization || '').replace('Bearer ', '');
  const claims = jwt.decode(token);
  if (!claims || claims.role !== 'admin') {
    return res.status(403).json({ error: 'forbidden' });
  }
  req.user = claims;
  next();
}

function requireUser(req, res, next) {
  const token = (req.headers.authorization || '').replace('Bearer ', '');
  try {
    req.user = jwt.verify(token, SECRET, { algorithms: ['HS256'] });
  } catch (err) {
    return res.status(401).json({ error: 'unauthorized' });
  }
  next();
}

module.exports = { router, requireAdmin, requireUser };
