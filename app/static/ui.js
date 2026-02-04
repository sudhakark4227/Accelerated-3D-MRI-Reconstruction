document.addEventListener('DOMContentLoaded', function() {
  const form = document.getElementById('upload-form');
  const overlay = document.getElementById('overlay');
  if (form && overlay) {
    form.addEventListener('submit', function() {
      overlay.classList.add('active');
    });
  }
  const formPair = document.getElementById('upload-form-pair');
  // multi-image form removed
});


