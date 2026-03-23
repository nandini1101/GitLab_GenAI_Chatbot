import { useState, useEffect } from 'react'
import axios from 'axios'
import RagWebsite from './Ragpage'
import { ToastContainer } from "react-toastify";
import "react-toastify/dist/ReactToastify.css";

function App() {
  return (
    <>
      <RagWebsite />
      <ToastContainer position="top-center" autoClose={3000} />
    </>
  )
}

export default App